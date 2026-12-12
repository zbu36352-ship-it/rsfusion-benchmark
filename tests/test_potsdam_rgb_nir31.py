import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'work'),str(ROOT/'tools')]
from prepare_potsdam_rgb_nir import extract
from potsdam_rgb_nir_adapter import AddInnovationBaseline,MeanInnovationBaseline,ORDER

def test_nir_axis_and_partial_edge_padding():
    a=np.zeros((5,7,4),np.uint8)
    a[...,3]=np.arange(35,dtype=np.uint8).reshape(5,7)
    seen=np.zeros((5,7),int)
    for y in range(0,5,4):
        for x in range(0,7,4):
            out=extract(a,x,y,4);h,w=min(4,5-y),min(4,7-x)
            np.testing.assert_array_equal(out[:h,:w],a[y:y+h,x:x+w,3])
            assert not out[h:,:].any() and not out[:,w:].any()
            seen[y:y+h,x:x+w]+=1
    assert (seen==1).all()

def test_add_mean_keep_independent_branches_and_backpropagate():
    class Scale(nn.Module):
        def forward(self,x):return x*2
    class Branch:
        stem=nn.Identity()
        stages=[Scale() for _ in range(4)]
    class Encoders:
        opt=Branch();sar=Branch()
    a=torch.ones(2,1,2,2,requires_grad=True);b=torch.full_like(a,3,requires_grad=True)
    for cls,factor in [(AddInnovationBaseline,1),(MeanInnovationBaseline,.5)]:
        model=cls(6,{'image_size':256});out=model.forward_features(Encoders(),a,b)
        for i,z in enumerate(out):torch.testing.assert_close(z,torch.full_like(z,4*2**(i+1)*factor))
        sum(z.sum() for z in out).backward()
        assert a.grad.abs().sum()>0 and b.grad.abs().sum()>0
        a.grad=None;b.grad=None
    assert len(ORDER)==len(set(ORDER))==31
    assert 'catnet' not in ORDER and 'beyond_rgb_virtual' not in ORDER


def test_queue_survives_failed_then_recovered_dependency_and_releases_lock(tmp_path):
    import json,fcntl,pytest
    from run_potsdam_rgb_nir31 import wait_for_dependency
    progress=tmp_path/'progress.json';plan=tmp_path/'plan.json';lock=tmp_path/'shared.lock'
    order=['one','two','three','four'];plan.write_text(json.dumps({'order':order}))
    progress.write_text(json.dumps({'status':'FAILED','completed':['one']}))
    stages=[{'status':'RUNNING','current':'four','completed':order[:3]},
            {'status':'COMPLETED','completed':order[:3]},
            {'status':'COMPLETED','completed':order}]
    observed=[]
    def advance(seconds):
        # A failed/recovering predecessor can acquire its normal serial lock.
        with lock.open('a') as other:
            fcntl.flock(other,fcntl.LOCK_EX|fcntl.LOCK_NB)
        progress.write_text(json.dumps(stages.pop(0)))
    with lock.open('a') as shared:
        wait_for_dependency(progress,shared,observed.append,0,advance)
        with lock.open('a') as other:
            with pytest.raises(BlockingIOError):fcntl.flock(other,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert [x['dependency_status'] for x in observed]==['FAILED','RUNNING','COMPLETED']
    assert not stages

def test_queue_cannot_start_while_serial_lock_is_held(tmp_path):
    import json,fcntl
    from run_potsdam_rgb_nir31 import wait_for_dependency
    progress=tmp_path/'progress.json';(tmp_path/'plan.json').write_text(json.dumps({'order':['one']}))
    progress.write_text(json.dumps({'status':'COMPLETED','completed':['one']}))
    observed=[]
    with (tmp_path/'lock').open('a') as predecessor,(tmp_path/'lock').open('a') as shared:
        fcntl.flock(predecessor,fcntl.LOCK_EX)
        def release(seconds):fcntl.flock(predecessor,fcntl.LOCK_UN)
        wait_for_dependency(progress,shared,observed.append,0,release)
    assert len(observed)==1 and not observed[0]['shared_lock_available']
