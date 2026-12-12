"""Real PIE CPU checks; separate child per method to release all model memory."""
import sys,json,subprocess,time,gc,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/innovation_r18_fpn64_20261022'
METHODS=['cmx_r18_fpn64','asanet_r18_fpn64','pad_r18_fpn64','cmfnet_r18_fpn64','ftransunet_r18_fpn64','esanet_se_r18_fpn64','sagate_r18_fpn64','multisenseseg_r18_fpn64','beyond_rgb_virtual_r18_fpn64','mobanet_r18_fpn64']
if len(sys.argv)==1:
    for name in METHODS:
        start=time.time()
        log=OUT/f'{name}_real_cpu.log'
        with log.open('w') as stream:
            p=subprocess.run([sys.executable,__file__,name],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        if p.returncode:
            print(name,'FAILED',log.read_text()[-6000:],flush=True);raise SystemExit(p.returncode)
        r=json.loads((OUT/f'{name}_real_cpu.json').read_text())
        print(name,'PASS',r['structural_check']['output_shape'],'CPU AdamW',r['optimizer_step']['optimizer_steps'],
              'params',r['structural_check']['params'],'seconds',round(time.time()-start,2),flush=True)
else:
    import torch,yaml
    from rsbench_innovation import build,runtime
    torch.set_num_threads(2)
    name=sys.argv[1]
    cfg=yaml.safe_load((ROOT/f'configs/innovation/resnet18/pie/full/{name}_seed2026.yaml').read_text())
    check=runtime.check(cfg,torch.device('cpu'),real_batch=True,backward=True)
    gc.collect();runtime.seed_all(cfg['seed'])
    model=build(cfg)
    batch=next(iter(runtime.make_loader(cfg,'train')))
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    before=model.encoders.opt.stem[0].weight.detach().clone()
    stats=runtime.train_epoch(cfg,model,[batch],optimizer)
    assert stats['optimizer_steps']==1 and stats['amp_skipped_updates']==0
    assert not torch.equal(before,model.encoders.opt.stem[0].weight)
    missing=[n for n,p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing,missing
    assert all(torch.isfinite(p).all() and (p.grad is None or torch.isfinite(p.grad).all()) for p in model.parameters())
    old=json.loads((OUT/'existing_source_before.json').read_text())
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==sha for p,sha in old.items())
    receipt={'method':name,'scope':'REAL_TRAIN_BATCH_AND_ONE_CPU_ADAMW_UPDATE','ranking_eligible':False,
        'structural_check':check,'optimizer_step':stats,'all_trainable_parameters_received_gradients':True,
        'parameter_breakdown':model.parameter_breakdown(),'old_source_unchanged':True,
        'precision':'CPU_FP32','cuda_amp_validated':False,'full_training_performed':False,
        'config_sha256':runtime.digest(cfg),'source_sha256':runtime.source_lock()['sha256']}
    runtime.write_json(OUT/f'{name}_real_cpu.json',receipt)

