import copy,json,hashlib
from pathlib import Path
import pytest,torch,yaml
from torch import nn
from torch.nn import functional as F
from rsbench_faithful_v2.model import FaithfulModel,validate_config

def config(method='pad_full_r18'):
    root=Path(__file__).resolve().parents[1]
    x=yaml.safe_load((root/f'configs/faithful_v2/resnet18/pie/full/{method}_seed2026.yaml').read_text())
    x.update(purpose='graph_check',train_crop=64,backbone_checkpoint=None)
    x['mechanism']['image_size']=64
    return x

def test_pad_source_operator_numerical_input_parameter_gradients_odd_even():
    from rsbench_faithful_v2.pad import PADFaithful
    from rsbench_m.interaction import module_source
    torch.set_num_threads(2)
    m=PADFaithful(3,{'image_size':64});source=module_source('pad')
    actual=m.fuse[0].double().eval();expected=source.PAD_module(192,penalty_weight=.1).double().eval()
    expected.load_state_dict(actual.state_dict(),strict=True)
    for h,w in [(7,9),(8,10)]:
        a=torch.randn(2,192,h,w,dtype=torch.double,requires_grad=True);b=torch.randn_like(a,requires_grad=True)
        aa=a.detach().clone().requires_grad_();bb=b.detach().clone().requires_grad_()
        x=actual(a,b);y=expected(aa,bb)
        torch.testing.assert_close(x,y,rtol=0,atol=0)
        torch.testing.assert_close(actual.penalty_loss,expected.penalty_loss,rtol=0,atol=0)
        gx=torch.autograd.grad(x.square().mean()+actual.penalty_loss,(a,b,*actual.parameters()))
        gy=torch.autograd.grad(y.square().mean()+expected.penalty_loss,(aa,bb,*expected.parameters()))
        for p,q in zip(gx,gy):torch.testing.assert_close(p,q,rtol=0,atol=0)

def test_pad_all_stages_normalized_feedback_head_and_full_objective():
    torch.set_num_threads(2);m=FaithfulModel(config()).train()
    seen={};handles=[]
    def mark(k):
        def f(mod,args,out):seen[k]=out
        return f
    for s in ('opt','sar'):
        for i,stage in enumerate(getattr(m.encoders,s).stages):handles.append(stage.register_forward_hook(mark(f'{s}{i}')))
    for i,cell in enumerate(m.fusion.fuse):handles.append(cell.register_forward_hook(mark(f'fuse{i}')))
    for i,cell in enumerate(m.fusion.feedback_opt):handles.append(cell.register_forward_hook(mark(f'q{i}')))
    for i,stage in enumerate(m.encoders.opt.stages[1:],1):
        def check(mod,args,i=i):assert args[0] is seen[f'q{i-1}']
        handles.append(stage.register_forward_pre_hook(check))
    a=torch.randn(2,3,64,64);b=torch.randn(2,1,64,64);target=torch.randint(0,6,(2,64,64))
    y=m(a,b);parts=m.loss_components(y,target)
    assert set(parts)=={'main','aux','amplitude'}
    total=m.loss_from_logits(y,target)
    main=F.cross_entropy(y,target)
    aux=F.cross_entropy(F.interpolate(m.fusion.auxiliary_logits['aux'],size=(64,64),mode='bilinear',align_corners=False),target)
    amplitude=sum(cell.penalty_loss for cell in m.fusion.fuse)
    torch.testing.assert_close(total,main+.4*aux+amplitude)
    assert y.shape==(2,6,64,64) and len(seen)==15
    total.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters() if p.requires_grad)
    for cell in m.fusion.fuse:assert cell.radius.grad is not None and cell.radius.grad.abs().sum()>0
    for h in handles:h.remove()
    assert not any(type(x).__name__=='FPN64' for x in m.modules())

def test_paper_penalty_policy_is_distinct_exact_frobenius_conversion():
    torch.set_num_threads(2)
    release=FaithfulModel(config()).eval();paper=FaithfulModel(config('pad_paperloss_r18')).eval()
    paper.load_state_dict(release.state_dict(),strict=True)
    a=torch.randn(2,3,64,64);b=torch.randn(2,1,64,64)
    with torch.no_grad():
        yr=release(a,b);yp=paper(a,b)
    torch.testing.assert_close(yr,yp,rtol=0,atol=0)
    for i,c in enumerate(paper.fusion.widths):
        h=64//(4*2**i);n=c*h*(h//2+1)
        expected=release.fusion.regularizers[f'amplitude_stage{i}']*n*(.5+i/6)/4
        torch.testing.assert_close(paper.fusion.regularizers[f'amplitude_stage{i}'],expected)
    assert paper.aux_loss!=release.aux_loss
    c=config();c['mechanism']['penalty_policy']='paper_scale_weighted_frobenius'
    with pytest.raises(ValueError,match='policy'):validate_config(c)

@pytest.mark.parametrize('method',['cmx_full_r18','asanet_full_r18','pad_full_r18','esanet_full_r18','sagate_full_r18'])
def test_required_objectives_and_pretrained_hash_survive_construction(method):
    c=config(method);c['loss_group']='structure_ce'
    if method!='cmx_full_r18':
        with pytest.raises(ValueError,match='objective'):validate_config(c)
    c=config(method);c['training_group']='frozen'
    m=FaithfulModel(c);assert not m.encoders.training
    from rsbench_mechanism.backbone import state_hash
    assert m.identity['initial_backbone_hashes']=={'opt':state_hash(m.encoders.opt),'sar':state_hash(m.encoders.sar)}
    m.train();assert not m.encoders.training

class Toy(nn.Module):
    _targets=FaithfulModel._targets
    objective_denominators=FaithfulModel.objective_denominators
    loss_components=FaithfulModel.loss_components
    loss_from_logits=FaithfulModel.loss_from_logits
    def __init__(self):
        super().__init__();self.method='esanet_full_r18';self.conv=nn.Conv2d(3,2,1)
        self.register_buffer('class_weights',torch.tensor([1.,3.]))
        self.fusion=nn.Module();self.fusion.auxiliary_weights={'side2':1.}
        self.fusion.auxiliary_target_rates={'side2':2}
    def forward(self,a,b):
        y=self.conv(a);self.fusion.auxiliary_logits={'side2':F.avg_pool2d(y,2)};return y

def test_actual_partial_accumulation_matches_full_weighted_multiscale_objective():
    from rsbench_faithful_v2.runtime import train_epoch
    torch.manual_seed(2);m=Toy();reference=copy.deepcopy(m)
    a=torch.randn(3,3,8,8);b=torch.randn(3,1,8,8);t=torch.randint(0,2,(3,8,8));t[0,:4]=255;t[1,:,3]=255
    opt=torch.optim.SGD(m.parameters(),lr=.03);optr=torch.optim.SGD(reference.parameters(),lr=.03)
    stats=train_epoch({'accumulation_steps':8,'amp':False,'grad_clip':None,'classes':2},m,
       [(a[:1],b[:1],t[:1],['one']),(a[1:],b[1:],t[1:],['two','three'])],opt)
    yr=reference(a,b);reference.loss_from_logits(yr,t).backward();optr.step()
    assert stats['optimizer_steps']==1 and stats['amp_skipped_updates']==0
    for p,q in zip(m.parameters(),reference.parameters()):torch.testing.assert_close(p,q,rtol=1e-6,atol=1e-7)

def test_v1_active_source_lock_unchanged():
    from rsbench_mechanism.runtime import source_lock
    root=Path(__file__).resolve().parents[1]
    before=json.loads((root/'reports/faithful_v2_r18_20261022/v1_source_before.json').read_text())
    assert before['sha256']==source_lock()['sha256']
