"""Plan the nine-config benchmark; training requires an explicit --execute.

PIE derives its entire training recipe from the user's existing 100-epoch YAML.
WHU deliberately fails until its own audited data config is provided.
"""
import argparse
import copy
import csv
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rsbench.data import audit_splits,verify_fingerprints
METHODS=('mean','concat','esanet_se','aff','iaff','phfnet_amf','cmx','asanet','sa_gate')
SEEDS=(2026,2027,2028)
# Exact controls inherited from current production training. Dataset-dependent
# labels/normalization/manifests/fingerprints must match within each dataset.
CONTROLS=('dataset','classes','opt_channels','sar_channels','pretrained','fusion_stages','feedback',
 'epochs','batch_size','workers','amp','lr','weight_decay','grad_clip','freeze_encoder_bn',
 'train_crop','strict_scene','manifests','label_map','normalization','class_names','protocol',
 'data_fingerprint_manifest','data_fingerprint_sha256','persistent_workers','prefetch_factor','amp_init_scale')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_lock():
    files=[*sorted((ROOT/'rsbench').glob('*.py')),ROOT/'run.py',ROOT/'measure_efficiency.py',
           ROOT/'third_party/source_manifest.json',*sorted((ROOT/'third_party').glob('*.py')),
           *[ROOT/'tools'/n for n in ['nine_benchmark.py','audit_nine_modules.py','check_nine_readiness.py']]]
    return {str(p.relative_to(ROOT)):sha(p) for p in files}


def validate_config(cfg):
    if cfg.get('method') not in METHODS:raise ValueError('Not a nine-config method')
    if cfg.get('fusion_stages')!=[2] or cfg.get('feedback') is not False:
        raise ValueError('This track requires Layer3-only, feedback=false')
    if cfg.get('epochs')!=100 or cfg.get('batch_size')!=16 or cfg.get('train_crop')!=256:
        raise ValueError('100 epochs, batch16 and crop256 are fixed to the current recipe')
    if cfg.get('seed')!=cfg.get('init_seed') or cfg['seed'] not in SEEDS:
        raise ValueError('Fixed three seeds and matching init_seed required')
    if cfg.get('label_map') is None or not cfg.get('data_fingerprint_sha256'):
        raise ValueError('Dataset labels and content fingerprint required')
    for key in ('opt','sar'):
        n=cfg['normalization'][key]
        if n.get('scale') is None or not n.get('mean') or not n.get('std'):
            raise ValueError('Unprepared normalization: '+key)
    if cfg.get('strict_scene') is not True:raise ValueError('Strict scene audit required')


def differences(a,b):
    # JSON run snapshots stringify YAML integer label keys; compare their meaning.
    normal=lambda x:json.loads(json.dumps(x))
    return {k:{'expected':a.get(k),'observed':b.get(k)} for k in CONTROLS if normal(a.get(k))!=normal(b.get(k))}


def inventory(base):
    matches={};rejected=[]
    for path in sorted((ROOT/'runs').rglob('test_metrics.json')):
        d=path.parent
        if not all((d/f).exists() for f in ('config.json','run_summary.json','model_spec.json','best.pt','environment.json')):continue
        cfg=json.loads((d/'config.json').read_text());method=cfg.get('method');seed=cfg.get('seed')
        if method not in METHODS or seed not in SEEDS or cfg.get('dataset')!=base.get('dataset'):continue
        result=json.loads(path.read_text());summary=json.loads((d/'run_summary.json').read_text())
        diff=differences(base,cfg)
        if diff or cfg.get('init_seed')!=seed or summary.get('completed_epochs')!=100 or result.get('synthetic_only') is not False:
            rejected.append({'folder':str(d),'differences':diff,'completed_epochs':summary.get('completed_epochs')});continue
        if not summary.get('test_model_evaluation_performed') or not summary.get('checkpoint_sha256'):continue
        ms=json.loads((d/'model_spec.json').read_text())
        if method=='iaff' and not ms.get('author_registered_unused_parameter_names'):
            rejected.append({'folder':str(d),'reason':'Old iAFF without author unused branch'});continue
        # Changed orchestration files alone do not prove numerical incompatibility.
        # Require the historical author snapshot for the actually used classes.
        used={'aff':['aff'],'iaff':['aff'],'cmx':['cmx'],'asanet':['asanet_layers'],
              'esanet_se':['esanet_fusion','esanet_utils'],'phfnet_amf':['phfnet','phfnet_functions'],'sa_gate':['sagate']}.get(method,[])
        old=json.loads((d/'environment.json').read_text()).get('upstream') or {}
        current=json.loads((ROOT/'third_party/source_manifest.json').read_text())
        if any(old.get(n,{}).get('sha256')!=current[n]['sha256'] for n in used):
            rejected.append({'folder':str(d),'reason':'Different/missing author source hash'});continue
        # Model/training/data math must be the same as the inspected current code.
        old_env=json.loads((d/'environment.json').read_text()).get('source_sha256',{})
        important=['rsbench/model.py','rsbench/data.py','rsbench/metrics.py','run.py']
        if any(old_env.get(k)!=sha(ROOT/k) for k in important):
            rejected.append({'folder':str(d),'reason':'Model/data/metrics/training source hash mismatch'});continue
        approved={sha(ROOT/'rsbench/fusion.py'),sha(ROOT/'reports/nine_config_setup/before_edit/rsbench/fusion.py')}
        if old_env.get('rsbench/fusion.py') not in approved:
            rejected.append({'folder':str(d),'reason':'Fusion wrapper differs from audited versions'});continue
        matches.setdefault((method,seed),[]).append(str(d))
    return matches,rejected


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['pie','whu'],default='pie')
    p.add_argument('--config',help='An audited dataset config; WHU requires this explicitly')
    p.add_argument('--execute',action='store_true')
    p.add_argument('--efficiency-only',action='store_true',help='Uniformly remeasure currently completed compatible checkpoints only')
    p.add_argument('--efficiency-round',default='round1',help='New measurement folder; existing outputs are never overwritten')
    args=p.parse_args()
    config=Path(args.config) if args.config else ROOT/('configs/pie_concat_100_resume.yaml' if args.dataset=='pie' else 'configs/whu.yaml')
    base=yaml.safe_load(config.read_text());probe=dict(base,method='concat',seed=2026,init_seed=2026)
    report=ROOT/'reports/nine_config_setup';report.mkdir(parents=True,exist_ok=True)
    if args.dataset=='whu' and (not args.config or 'WHU' not in str(base.get('dataset'))):
        print('WHU BLOCKED: supply an audited WHU config with manifests, train-only normalization, labels and fingerprints; no PIE settings are copied.')
        return
    validate_config(probe)
    matches,rejected=inventory(base)
    configs=ROOT/'configs/nine_l3'/args.dataset;configs.mkdir(parents=True,exist_ok=True)
    rows=[]
    for method in METHODS:
        for seed in SEEDS:
            cfg=copy.deepcopy(base);cfg.update(method=method,seed=seed,init_seed=seed)
            validate_config(cfg)
            target=configs/f'{method}_seed{seed}.yaml'
            text=yaml.safe_dump(cfg,sort_keys=False)
            if not target.exists() or target.read_text()!=text:target.write_text(text)
            candidates=matches.get((method,seed),[])
            rows.append({'method':method,'seed':seed,'status':'EXISTING_COMPATIBLE' if candidates else 'MISSING',
                         'source_run':candidates[0] if candidates else '', 'config':str(target),
                         'output':str(ROOT/'runs'/f'{args.dataset}_nine_l3_v1'/f'{method}_seed{seed}')})
    plan={'dataset':args.dataset,'seeds':list(SEEDS),'methods':list(METHODS),'total':len(rows),
          'existing':sum(r['status']=='EXISTING_COMPATIBLE' for r in rows),'missing':sum(r['status']=='MISSING' for r in rows),
          'source_lock':source_lock(),'rows':rows,'excluded_runs':rejected,
          'scope':'author-code modules in common R18+FPN L3 no-feedback track; not native paper systems; plan does not rerun training'}
    planpath=report/f'{args.dataset}_plan.json';planpath.write_text(json.dumps(plan,indent=2))
    with (report/f'{args.dataset}_matrix.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps({k:plan[k] for k in ('dataset','total','existing','missing')},indent=2))
    if not args.execute:
        if args.efficiency_only:print('Efficiency jobs:',plan['existing']*2,'(FP32/AMP; trained checkpoints only)')
        return
    audit=json.loads((report/'module_equivalence.json').read_text())
    if audit.get('status')!='PASS' or audit.get('case_count')!=180:raise RuntimeError('Complete nine-module source audit first')
    manifest=json.loads((ROOT/'third_party/source_manifest.json').read_text())
    if audit.get('source_sha256')!={k:v['sha256'] for k,v in manifest.items()}:
        raise RuntimeError('Module source audit is stale')
    filename='execution_readiness.json' if args.dataset=='pie' else 'whu_execution_readiness.json'
    evidence=json.loads((report/filename).read_text())
    if evidence.get('status')!='PASS' or evidence.get('source_lock')!=source_lock():
        raise RuntimeError('Source changed or end-to-end readiness not verified; rerun tools/check_nine_readiness.py')
    if evidence.get('dataset')!=base['dataset'] or differences(base,evidence.get('config_controls',{})):
        raise RuntimeError('Readiness belongs to another dataset/recipe; check the selected dataset config first')
    audit_splits(base['manifests'],True);verify_fingerprints(base)
    if args.efficiency_only:
        jobs=[(row,mode) for row in rows if row['status']=='EXISTING_COMPATIBLE' for mode in ['fp32','amp']]
        random.Random(2026).shuffle(jobs)
        dest=ROOT/'runs'/f'{args.dataset}_nine_l3_efficiency'/args.efficiency_round
        dest.mkdir(parents=True,exist_ok=False)
        (dest/'schedule.json').write_text(json.dumps({'source_lock':source_lock(),'jobs':jobs,'batch':1,'size':256,'warmup':20,'repeats':100,'timing_scope':'resident tensor CUDA events; excludes data loader/H2D'},indent=2))
        for row,mode in jobs:
            checkpoint=Path(row['source_run'])/'best.pt'
            summary=json.loads((checkpoint.parent/'run_summary.json').read_text())
            if sha(checkpoint)!=summary['checkpoint_sha256']:raise RuntimeError('Checkpoint hash mismatch')
            cmd=[sys.executable,str(ROOT/'measure_efficiency.py'),'--config',row['config'],'--checkpoint',str(checkpoint),
                 '--output',str(dest/f"{row['method']}_seed{row['seed']}_{mode}.json"),'--size','256','--batch','1','--warmup','20','--repeats','100']
            if mode=='amp':cmd.append('--amp')
            subprocess.run(cmd,cwd=ROOT,check=True)
        return
    for row in rows:
        if row['status']=='EXISTING_COMPATIBLE':
            d=Path(row['source_run']);s=json.loads((d/'run_summary.json').read_text())
            if sha(d/'best.pt')!=s['checkpoint_sha256']:raise RuntimeError('Existing checkpoint mismatch: '+str(d))
            continue
        out=Path(row['output'])
        if out.exists():raise RuntimeError('Output already exists; inspect/explicitly resume it: '+str(out))
        subprocess.run([sys.executable,str(ROOT/'run.py'),'--config',row['config'],'--output',str(out)],cwd=ROOT,check=True)
        for mode in ['fp32','amp']:
            cmd=[sys.executable,str(ROOT/'measure_efficiency.py'),'--config',row['config'],'--checkpoint',str(out/'best.pt'),
                 '--output',str(out/f'efficiency_{mode}.json'),'--size','256','--batch','1','--warmup','20','--repeats','100']
            if mode=='amp':cmd.append('--amp')
            subprocess.run(cmd,cwd=ROOT,check=True)


if __name__=='__main__':main()
