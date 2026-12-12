"""Actual train-split check and one CPU AdamW step; never full training/accuracy."""
from pathlib import Path
import sys,subprocess,os,json,time
ROOT=Path('/root/projects/rsfusion-benchmark');OUT=ROOT/'reports/faithful_v2_r18_20261022'
METHODS=['pad_full_r18','asanet_full_r18','cmx_full_r18','esanet_full_r18','sagate_full_r18','pad_paperloss_r18']
if len(sys.argv)==1:
    for name in METHODS:
        start=time.time()
        with (OUT/f'{name}_real.log').open('w') as log:
            result=subprocess.run([str(ROOT/'.venv/bin/python'),__file__,name],cwd=ROOT,
                env={**os.environ,'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','PYTHONPATH':str(ROOT)},stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            print(name,'FAILED', (OUT/f'{name}_real.log').read_text()[-5000:],flush=True);raise SystemExit(result.returncode)
        r=json.loads((OUT/f'{name}_real_cpu.json').read_text())
        print(name,r['structural_check']['status'],r['structural_check']['output_shape'],
              'CPU_AdamW_steps',r['optimizer_step']['optimizer_steps'],'seconds',round(time.time()-start,2),flush=True)
else:
    import torch,yaml
    from rsbench_faithful_v2 import runtime,build
    from rsbench_mechanism.runtime import source_lock as v1_lock
    name=sys.argv[1];config=yaml.safe_load((ROOT/f'configs/faithful_v2/resnet18/pie/full/{name}_seed2026.yaml').read_text())
    torch.set_num_threads(2)
    # Public CLI-equivalent full forward/backward on audited real data.
    check=runtime.check(config,torch.device('cpu'),real_batch=True,backward=True)
    runtime.seed_all(config['seed']);model=build(config)
    batch=next(iter(runtime.make_loader(config,'train',0)))
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['lr'],weight_decay=config['weight_decay'])
    before=model.encoders.opt.stem[0].weight.detach().clone()
    stats=runtime.train_epoch(config,model,[batch],optimizer)
    assert stats['optimizer_steps']==1 and stats['amp_skipped_updates']==0
    assert not torch.equal(before,model.encoders.opt.stem[0].weight),'host failed to update'
    assert all(torch.isfinite(p).all() for p in model.parameters())
    for p in model.parameters():
        if p.grad is not None:assert torch.isfinite(p.grad).all()
    prior=json.loads((OUT/'v1_source_before.json').read_text())
    assert v1_lock()['sha256']==prior['sha256'],'Active V1 source changed'
    runtime.write_json(OUT/f'{name}_real_cpu.json',{'method':name,'structural_check':check,'optimizer_step':stats,
        'scope':'REAL_TRAIN_BATCH_STRUCTURAL_AND_ONE_CPU_ADAMW_UPDATE','ranking_eligible':False,
        'device':'cpu','precision':'FP32','GPU_AMP_validated':False,'long_training_performed':False,
        'accumulation_scope':'one real microbatch; exact multi-microbatch weighting separately unit-tested',
        'v1_source_unchanged':True,'config_sha256':runtime.digest(config),'source_sha256':runtime.source_lock()['sha256']})
