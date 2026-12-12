import ast
import importlib.util
import json
import pytest
import torch
from rsbench_mechanism.scan import (scan_preflight,build_scan,ScanDependencyBlocked,
    checked_file,source_classes,load_scan_class,SPECS)


@pytest.mark.parametrize('method',['mcf_mc_ss2d','msf_spatial','m3_crossscan'])
def test_exact_kernel_required_and_source_checks(method):
    report=scan_preflight(method)
    assert report['source_identity']['failures']==[]
    assert not report['native_or_full_paper_reproduction']
    if importlib.util.find_spec(SPECS[method]['kernel']) is None:
        assert not report['ready']
        assert any(SPECS[method]['kernel'] in b for b in report['blockers'])
        with pytest.raises(ScanDependencyBlocked): build_scan(method,[32]*4,{})
    bad=scan_preflight(method,dict(scan_backend='torch'))
    assert any('substitute' in b for b in bad['blockers'])


def test_distinct_parameter_exchange_and_task_removal_identities():
    reports={k:scan_preflight(k) for k in SPECS}
    assert reports['mcf_mc_ss2d']['feedback'] is False
    assert reports['msf_spatial']['feedback'] is True
    assert 'delta/B/C' in reports['msf_spatial']['mechanism']
    assert 'own delta/C/D' in reports['m3_crossscan']['mechanism']
    assert reports['msf_spatial']['adaptation_grade']=='C'
    assert any('CLIP' in s for s in reports['m3_crossscan']['removes'])
    assert scan_preflight('unknown') is None
    assert build_scan('unknown',[32]*4,{}) is None
    assert not scan_preflight('mcf_mc_ss2d',dict(feedback=True))['ready']


def test_m3_real_source_cross_scan_merge_and_gradients_without_ssm_surrogate():
    # Only reorder/merge are exercised; this is not a fake selective-scan kernel.
    source=source_classes('m3amba','net/csms6s.py',['CrossScan','CrossMerge'])
    x=torch.arange(2*3*4*5,dtype=torch.float32).reshape(2,3,4,5).requires_grad_()
    xs=source.CrossScan.apply(x)
    torch.testing.assert_close(xs[:,0],x.flatten(2))
    torch.testing.assert_close(xs[:,1],x.transpose(2,3).flatten(2))
    torch.testing.assert_close(xs[:,2:],xs[:,:2].flip(-1))
    y=source.CrossMerge.apply(xs.view(2,4,3,4,5)).view_as(x)
    torch.testing.assert_close(y,x*4)
    y.sum().backward(); torch.testing.assert_close(x.grad,torch.full_like(x,4))


def test_m3_original_class_constructs_with_real_source_kernel_wrappers(monkeypatch):
    # Constructor only, no scan forward and no substitution for missing CUDA.
    from rsbench_m.specialized import ROOT
    monkeypatch.syspath_prepend(str(ROOT/'third_party_m/pyramid/dependencies'))
    klass=load_scan_class('m3_crossscan')
    model=klass(d_model=32,forward_type='v2')
    assert model.x_proj_weight_hsi.shape==model.x_proj_weight_lidar.shape
    assert model.A_logs_hsi.shape==model.A_logs_lidar.shape
    assert model.forward_core.keywords['SelectiveScan'].__name__=='SelectiveScanCore'


@pytest.mark.parametrize('method',['mcf_mc_ss2d','msf_spatial','m3_crossscan'])
def test_cuda_operator_output_and_input_gradient_parity_when_genuine_kernel_exists(method):
    report=scan_preflight(method)
    if not report['ready'] or not torch.cuda.is_available():
        pytest.skip('Genuine scan dependency unavailable: '+str(report['blockers']))
    torch.manual_seed(91)
    schedule=build_scan(method,[32]*4,{}).cuda().eval()
    a=torch.randn(2,32,4,4,device='cuda',requires_grad=True)
    b=torch.randn_like(a,requires_grad=True)
    x=a.detach().clone().requires_grad_(); y=b.detach().clone().requires_grad_()
    actual=schedule.after_stage(0,a,b)
    klass=load_scan_class(method)
    if method=='mcf_mc_ss2d':
        ref=klass(d_model=32,d_state=16,ssm_ratio=2.,k_group=8).cuda().eval()
        ref.load_state_dict(schedule.scans[0].state_dict()); expected=x,y,ref(x,y)
    elif method=='msf_spatial':
        ref=klass(hidden_dim1=32,hidden_dim2=32,d_state=16,expand=.5,drop_path=0).cuda().eval()
        ref.load_state_dict(schedule.scans[0].state_dict()); xx,yy=ref(x,y); expected=xx,yy,(xx+yy)*.5
    else:
        ref=klass(d_model=32,d_state=16,ssm_ratio=2.,forward_type='v2',channel_first=False).cuda().eval()
        ref.load_state_dict(schedule.scans[0].state_dict())
        nx=schedule.norms[0](x.permute(0,2,3,1).contiguous()); ny=schedule.norms[0](y.permute(0,2,3,1).contiguous())
        dx,dy=ref(nx,ny); xx=x+dx.permute(0,3,1,2); yy=y+dy.permute(0,3,1,2); expected=xx,yy,(xx+yy)*.5
    for p,q in zip(actual,expected): torch.testing.assert_close(p,q)
    ga=torch.autograd.grad(sum(z.square().mean() for z in actual),(a,b))
    gr=torch.autograd.grad(sum(z.square().mean() for z in expected),(x,y))
    for p,q in zip(ga,gr): torch.testing.assert_close(p,q,rtol=3e-4,atol=3e-5)

def test_genuine_mamba_kernel_against_official_reference_and_dtype_gate():
    from rsbench_mechanism.scan import load_mamba_interface
    report=scan_preflight('msf_spatial')
    if not report['ready'] or not torch.cuda.is_available(): pytest.skip(str(report['blockers']))
    interface=load_mamba_interface()
    torch.manual_seed(419)
    tensors=[torch.randn(2,8,16,device='cuda')*.1,torch.randn(2,8,16,device='cuda')*.1,
             -torch.rand(8,4,device='cuda'),torch.randn(2,2,4,16,device='cuda')*.1,
             torch.randn(2,2,4,16,device='cuda')*.1,torch.randn(8,device='cuda')*.1,
             torch.randn(8,device='cuda')*.1]
    actual_inputs=[x.detach().requires_grad_() for x in tensors]
    expected_inputs=[x.detach().clone().requires_grad_() for x in tensors]
    def run(fn,x): return fn(*x[:6],delta_bias=x[6],delta_softplus=True)
    actual=run(interface.selective_scan_fn,actual_inputs)
    expected=run(interface.selective_scan_ref,expected_inputs)
    torch.testing.assert_close(actual,expected,rtol=3e-4,atol=3e-5)
    ga=torch.autograd.grad(actual.square().mean(),actual_inputs)
    gr=torch.autograd.grad(expected.square().mean(),expected_inputs)
    for a,b in zip(ga,gr): torch.testing.assert_close(a,b,rtol=5e-4,atol=3e-6)
    # The bounded specialization promises FP32, never silently pretends Half support.
    with pytest.raises(RuntimeError,match='FP32-only'):
        interface.selective_scan_fn(actual_inputs[0].half(),actual_inputs[1].half(),
            actual_inputs[2],actual_inputs[3].half(),actual_inputs[4].half(),actual_inputs[5],delta_bias=actual_inputs[6],delta_softplus=True)