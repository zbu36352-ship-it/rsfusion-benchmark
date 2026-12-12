import importlib.util
from pathlib import Path
import torch
import pytest
spec=importlib.util.spec_from_file_location('mcanet_recovery',Path(__file__).resolve().parents[1]/'tools/mcanet_fp32_recovery.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
def test_fp16_score_overflow_is_finite_with_recovery():
    device='cuda'
    args=[torch.full((1,2,256),20.,device=device,dtype=torch.float16,requires_grad=True),
          torch.full((1,2,256),20.,device=device,dtype=torch.float16,requires_grad=True),
          torch.full((1,256,4),20.,device=device,dtype=torch.float16,requires_grad=True),
          torch.full((1,256,4),20.,device=device,dtype=torch.float16,requires_grad=True),
          torch.randn(1,4,8,device=device,dtype=torch.float16,requires_grad=True),
          torch.randn(1,4,8,device=device,dtype=torch.float16,requires_grad=True)]
    with torch.autocast('cuda'):
        assert not torch.isfinite(args[0]@args[2]).all()
        result=m.fp32_attend(*args)
    assert result.dtype==torch.float32 and torch.isfinite(result).all()
    result.sum().backward()
    assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in args)

def test_recovery_preserves_attention_algebra_and_gradients():
    torch.manual_seed(123)
    shapes=[(2,3,4),(2,3,4),(2,4,5),(2,4,5),(2,5,6),(2,5,6)]
    a=[torch.randn(s,requires_grad=True) for s in shapes]
    b=[x.detach().clone().requires_grad_() for x in a]
    from rsbench_innovation.extended import ChunkedMCAM
    expected=ChunkedMCAM.attend(*a)
    actual=m.fp32_attend(*b)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    expected.sum().backward();actual.sum().backward()
    for x,y in zip(a,b):torch.testing.assert_close(x.grad,y.grad,rtol=0,atol=0)

def test_recovery_rejects_corrupt_checkpoint_tensors():
    with pytest.raises(ValueError,match='Nonfinite'):
        m.check_finite({'state':[torch.tensor([float('nan')])]})
