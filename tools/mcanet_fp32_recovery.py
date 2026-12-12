"""Audited, isolated MCAM FP32-attention recovery; original sources/runs stay intact."""
import argparse, copy, hashlib, json, os, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch, yaml
from rsbench_innovation import runtime as rt
from rsbench_innovation.extended import ChunkedMCAM
ROOT=Path(__file__).resolve().parents[1]
DEFAULT=ROOT/'runs/innovation_whu_selected7_seed100_b16_serial_20261025_224654_3460005'
POLICY='MCAM_ATTENTION_FP32_V1'


def fp32_attend(qs,qo,ks,ko,vs,vo):
    # Preserve source algebra. FP16 QK scores can exceed 65504 before softmax.
    with torch.autocast(qs.device.type,enabled=False):
        qs,qo,ks,ko,vs,vo=(x.float() for x in (qs,qo,ks,ko,vs,vo))
        joint=torch.softmax(qs@ks,dim=-1)*torch.softmax(qo@ko,dim=-1)
        return (joint@vs)*(joint@vo)


def enable_patch():
    ChunkedMCAM.attend=staticmethod(fp32_attend)
    original=rt.source_lock
    def source_lock():
        source=original()
        source['numerical_recovery']={
            'policy':POLICY,'implementation_sha256':rt.file_sha(Path(__file__)),
            'scope':'MCAM QK, softmax, attention-map product, value aggregation and product in FP32',
            'base_source_sha256':source.pop('sha256')}
        source['sha256']=rt.digest(source)
        return source
    rt.source_lock=source_lock


def check_finite(value,path='checkpoint'):
    if isinstance(value,torch.Tensor):
        if (value.is_floating_point() or value.is_complex()) and not torch.isfinite(value).all():
            raise ValueError('Nonfinite '+path)
    elif isinstance(value,dict):
        for k,v in value.items():check_finite(v,path+'/'+str(k))
    elif isinstance(value,(tuple,list)):
        for i,v in enumerate(value):check_finite(v,path+'/'+str(i))


def prepare(parent,dest):
    old=parent/'full/mcanet_r18_fpn64'
    cfg=yaml.safe_load((parent/'locked_configs/mcanet_r18_fpn64_seed100.yaml').read_text())
    assert cfg['method']=='mcanet_r18_fpn64' and cfg['amp'] is True
    assert cfg['microbatch']==16 and cfg['accumulation_steps']==1
    locks=json.loads((old/'locks.json').read_text())
    assert locks['source']==rt.canonical(rt.source_lock()),'Original source changed; migration refused'
    assert locks['config_sha256']==rt.digest(cfg),'Original config changed'
    rt.validate_pilot_receipt(cfg)
    state=torch.load(old/'last.pt',map_location='cpu',weights_only=False)
    best=torch.load(old/'best.pt',map_location='cpu',weights_only=False)
    assert state['locks']==locks and best['locks']==locks
    assert len(state['history'])==state['epoch_completed']+1
    assert state['device']=='cuda'
    for key in ('model','optimizer'):check_finite(state[key],key)
    check_finite(best['model'],'best_model')
    pilot_cfg=copy.deepcopy(cfg)
    pilot_cfg.pop('pilot_receipt',None);pilot_cfg['recipe_status']='PILOT_REQUIRED'
    dest.mkdir(parents=True,exist_ok=False)
    enable_patch()
    print('Running fresh pilot for explicit FP32-attention policy',flush=True)
    rt.train(pilot_cfg,torch.device('cuda'),dest/'pilot',pilot=True)
    receipt=dest/'pilot/receipt.json'
    cfg['pilot_receipt']={'path':str(receipt.resolve()),'sha256':rt.file_sha(receipt)}
    rt.validate_pilot_receipt(cfg)
    new_locks=copy.deepcopy(locks)
    new_locks['source']=rt.canonical(rt.source_lock())
    new_locks['config_sha256']=rt.digest(cfg)
    full=dest/'full';full.mkdir()
    provenance={
        'policy':POLICY,'original_run':str(old),'original_checkpoint_sha256':rt.file_sha(old/'last.pt'),
        'original_best_sha256':rt.file_sha(old/'best.pt'),'original_locks':locks,
        'original_epochs_completed':state['epoch_completed']+1,
        'precision_change_starts_at_epoch':state['epoch_completed']+2,
        'status':'MIXED_PRECISION_HISTORY_EXPLICIT_NUMERICAL_RECOVERY',
        'preserved':'model, optimizer, scheduler, scaler, RNG, history and best validation checkpoint',
        'note':'Epochs before recovery used original FP16 attention; later epochs use FP32 attention. Not an unchanged-recipe run.'}
    rt.write_json(dest/'recovery.json',provenance)
    cfg_path=dest/'locked_config.yaml'
    cfg_path.write_text(yaml.safe_dump(cfg,sort_keys=False))
    rt.write_json(full/'config.json',cfg);rt.write_json(full/'locks.json',new_locks)
    state['locks']=new_locks;best['locks']=new_locks
    torch.save(state,full/'last.pt');torch.save(best,full/'best.pt')
    rt.write_json(full/'history.json',state['history'])
    print('Prepared recovery at',dest,'next epoch',state['epoch_completed']+2,flush=True)


class VerifiedBoundary(BaseException):pass


def run(dest,stop_after_epoch=None):
    enable_patch()
    cfg=yaml.safe_load((dest/'locked_config.yaml').read_text())
    provenance=json.loads((dest/'recovery.json').read_text())
    assert provenance['policy']==POLICY
    # Include provenance in completed receipts, without changing the saved lock protocol.
    write=rt.write_json
    def write_json(path,value):
        if Path(path).name=='receipt.json':
            value=copy.deepcopy(value);value['numerical_recovery']=provenance
        write(path,value)
    rt.write_json=write_json
    calls=0
    if stop_after_epoch is not None:
        state=torch.load(dest/'full/last.pt',map_location='cpu',weights_only=False)
        allowed=stop_after_epoch-state['epoch_completed']-1
        assert allowed>0,'Requested verification boundary already completed'
        original=rt.train_epoch
        def train_epoch(*args,**kwargs):
            nonlocal calls
            if calls>=allowed:raise VerifiedBoundary()
            calls+=1
            return original(*args,**kwargs)
        rt.train_epoch=train_epoch
    try:
        rt.train(cfg,torch.device('cuda'),dest/'full',resume=dest/'full/last.pt')
    except VerifiedBoundary:
        print('VERIFIED through epoch',stop_after_epoch,'checkpoint saved; intentionally stopped',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','run'])
    p.add_argument('--original-root',type=Path,default=DEFAULT)
    p.add_argument('--dest',type=Path,default=DEFAULT/'mcanet_fp32_recovery_v1')
    p.add_argument('--stop-after-epoch',type=int)
    args=p.parse_args()
    torch.set_num_threads(2)
    if args.action=='prepare':prepare(args.original_root.resolve(),args.dest.resolve())
    else:run(args.dest.resolve(),args.stop_after_epoch)

if __name__=='__main__':main()
