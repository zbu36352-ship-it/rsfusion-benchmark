"""One-epoch concat pipeline diagnostic, checked against completed WHU seed100.

Default: real-batch backward check, existing one-epoch pilot (full training/val
sets), three fixed test tiles, and GPU timing with the formal timing settings.
All outputs are NON-RANKING diagnostics. --plan does not construct a model.
"""
import argparse
import copy
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import yaml

POTSDAM=ROOT/'configs/innovation/resnet18/potsdam/full/concat_r18_fpn64_seed100.yaml'
WHU_CONFIG=ROOT/'configs/innovation/resnet18/whu/full/concat_r18_fpn64_seed100.yaml'
WHU_RUN=ROOT/'runs/innovation_whu_seed100_b16_serial_20261024_223505_109939/full/concat_r18_fpn64'
ALLOWED_DIFFERENCES={'dataset','classes','class_names','manifests','label_map','normalization',
 'protocol','data_fingerprint_manifest','data_fingerprint_sha256','split_sha256',
 'experiment_cohort','dataset_repository','dataset_revision','auxiliary_modality',
 'metric_scope','preparation_report','recipe_status','pilot_receipt'}


def compare():
    from rsbench_innovation.runtime import canonical, digest
    from rsbench_innovation.model import validate_config
    actual=json.loads((WHU_RUN/'config.json').read_text())
    receipt=json.loads((WHU_RUN/'receipt.json').read_text())
    if receipt['status']!='COMPLETED' or receipt['scope']!='TRAINED_SHARED_BACKBONE_BENCHMARK':
        raise ValueError('WHU reference must be a completed formal run')
    if receipt['config_sha256']!=digest(actual):raise ValueError('WHU config snapshot receipt mismatch')
    whu=yaml.safe_load(WHU_CONFIG.read_text())
    potsdam=yaml.safe_load(POTSDAM.read_text())
    for cfg in (whu,potsdam):validate_config(cfg)
    a,b,c=map(canonical,(actual,whu,potsdam))
    unexpected={k:[a.get(k),c.get(k)] for k in a.keys()|c.keys() if a.get(k)!=c.get(k) and k not in ALLOWED_DIFFERENCES}
    whu_unexpected={k:[a.get(k),b.get(k)] for k in a.keys()|b.keys() if a.get(k)!=b.get(k) and k not in {'recipe_status','pilot_receipt'}}
    if unexpected or whu_unexpected:raise ValueError({'unexpected_training_differences':unexpected,'whu_yaml_drift':whu_unexpected})
    if potsdam['seed']!=100 or potsdam['init_seed']!=100 or potsdam['epochs']!=100:
        raise ValueError('Expected unchanged seed100 and full budget100')
    keys=['method','seed','init_seed','epochs','optimizer','lr','weight_decay','scheduler',
          'microbatch','accumulation_steps','effective_batch_size','train_crop','amp',
          'amp_init_scale','grad_clip','workers','backbone','head','backbone_checkpoint',
          'eval_batch_size','eval_mode','eval_tile_size','train_tail_policy']
    record={'status':'PASS','whu_actual_config':str(WHU_RUN/'config.json'),
      'whu_yaml':str(WHU_CONFIG),'potsdam_config':str(POTSDAM),
      'training_settings_match_completed_whu':True,'matched_settings':{k:potsdam.get(k) for k in keys},
      'only_allowed_dataset_and_run_state_differences':sorted(k for k in a.keys()|c.keys() if a.get(k)!=c.get(k)),
      'pilot_epochs_executed':min(int(potsdam.get('pilot_epochs',1)),2),
      'test_smoke_count':3,'efficiency':{'size':256,'batch':1,'warmup':20,'repeats':100,'precision':'AMP'},
      'ranking_eligible':False,'scope':'PILOT_PIPELINE_DIAGNOSTIC_NOT_FORMAL_ACCURACY'}
    return potsdam,record


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',action='store_true')
    p.add_argument('--device',default='cuda')
    p.add_argument('--run-dir',type=Path)
    a=p.parse_args()
    cfg,comparison=compare()
    if a.plan:
        print(json.dumps(comparison,indent=2,ensure_ascii=False));return
    import numpy as np
    import torch
    from rsbench.data import PairedDataset
    from rsbench_innovation import runtime
    from rsbench_innovation.model import build
    if a.device!='cuda' or not torch.cuda.is_available():raise ValueError('CUDA required for this diagnostic')
    torch.set_num_threads(2)
    run=a.run_dir.resolve() if a.run_dir else ROOT/'runs'/f'potsdam_concat_seed100_pilot_{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}'
    run.mkdir(parents=True,exist_ok=False)
    runtime.write_json(run/'hyperparameter_comparison.json',comparison)
    print(f'Outputs: {run}',flush=True)
    env=os.environ.copy()
    env.setdefault('OMP_NUM_THREADS','2');env.setdefault('MKL_NUM_THREADS','2')
    env['PYTHONUNBUFFERED']='1'
    cli=[sys.executable,str(ROOT/'tools/innovation_benchmark.py')]
    def invoke(arguments,log):
        with (run/log).open('w') as stream:
            proc=subprocess.Popen(cli+arguments,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            for line in proc.stdout:
                print(line,end='',flush=True);stream.write(line);stream.flush()
            if proc.wait()!=0:raise RuntimeError(f'Command failed; inspect {run/log}')
    invoke(['--check','--real-batch','--backward','--device','cuda','--config',str(POTSDAM),'--output',str(run/'real_batch_check.json')],'real_batch_check.log')
    invoke(['--train','--pilot','--device','cuda','--config',str(POTSDAM),'--run-dir',str(run/'pilot')],'pilot.log')
    receipt=json.loads((run/'pilot/receipt.json').read_text())
    if receipt['status']!='COMPLETED' or receipt['scope']!='PILOT_NOT_BENCHMARK':raise ValueError('Incomplete pilot')
    if receipt['config_sha256']!=runtime.digest(cfg) or receipt['source_sha256']!=runtime.source_lock()['sha256']:
        raise ValueError('Pilot config/source identity mismatch')
    checkpoint=run/'pilot/best.pt'
    if runtime.file_sha(checkpoint)!=receipt['checkpoint_sha256']:raise ValueError('Checkpoint checksum mismatch')
    device=torch.device('cuda')
    model=build(cfg).to(device).eval()
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    model.load_state_dict(state['model'],strict=True)
    # This is explicitly not the ranked profile() API: that API requires full
    # formal training. We do not alter/forge its receipt or eligibility checks.
    ds=PairedDataset(cfg['manifests']['test'],cfg,train=False)
    selected=[0,len(ds)//2,len(ds)-1]
    checks=[]
    with torch.inference_mode():
        for index in selected:
            x,y,t,key=ds[index]
            x,y=x[None].to(device),y[None].to(device)
            with torch.autocast('cuda',enabled=bool(cfg['amp'])):
                logits=runtime.predict_evaluation(cfg,model,x,y)
            assert logits.shape==(1,6,512,512) and torch.isfinite(logits).all()
            checks.append({'id':key,'logits_shape':list(logits.shape),'valid_pixels':int((t!=255).sum()),'finite':True})
            del logits,x,y,t
    runtime.write_json(run/'test_smoke.json',{'status':'PASS','ranking_eligible':False,'scope':'THREE_FIXED_TEST_TILES_FORWARD_ONLY_NO_TEST_ACCURACY','samples':checks})
    torch.cuda.empty_cache()
    x=torch.randn(1,3,256,256,device=device);y=torch.randn(1,1,256,256,device=device)
    with torch.inference_mode(),torch.autocast('cuda',enabled=bool(cfg['amp'])):
        for _ in range(20):model(x,y)
        torch.cuda.synchronize();baseline=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
        timings=[]
        for _ in range(100):
            begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
            begin.record();model(x,y);end.record();end.synchronize();timings.append(begin.elapsed_time(end))
    timing={'status':'PASS','scope':'PILOT_GPU_TIMING_DIAGNOSTIC_NOT_RANKED','ranking_eligible':False,
      'input_size':256,'batch':1,'precision':'AMP','warmup':20,'repeats':100,
      'p50_ms':float(np.percentile(timings,50)),'p95_ms':float(np.percentile(timings,95)),
      'throughput_samples_per_second':1000./float(np.mean(timings)),
      'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'incremental_peak_bytes':torch.cuda.max_memory_allocated()-baseline,
      'gpu':torch.cuda.get_device_name(),'checkpoint_sha256':receipt['checkpoint_sha256'],
      'all_timing_samples_ms':timings,'timing_scope':'full model GPU-resident inputs; excludes disk loading and transfer'}
    runtime.write_json(run/'efficiency_smoke.json',timing)
    result={'status':'PASS','scope':'PILOT_PIPELINE_DIAGNOSTIC_NOT_FORMAL_ACCURACY','ranking_eligible':False,
      'run_dir':str(run),'training_hyperparameters_match_whu':True,'pilot_epochs':receipt['epochs_completed'],
      'test_smoke_samples':len(checks),'formal_100epoch_training_started':False}
    runtime.write_json(run/'diagnostic_summary.json',result)
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
