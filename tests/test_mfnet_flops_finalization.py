import importlib.util
from pathlib import Path
import pytest
import torch
spec=importlib.util.spec_from_file_location('mfnet_finalize',Path(__file__).resolve().parents[1]/'tools/finalize_mfnet_flops.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def test_fp32_near_zero_rounding_accepted_with_same_predictions():
    expected=torch.tensor([[[[0.]],[[1.]]]])
    actual=expected.clone();actual[0,0,0,0]=2.4e-6
    with pytest.raises(AssertionError):torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6)
    evidence=m.parity(actual,expected)
    assert evidence['argmax_predictions_equal']
    assert evidence['max_absolute_difference']<3e-6

def test_large_instrumentation_error_is_rejected():
    expected=torch.tensor([[[[0.]],[[1.]]]])
    actual=expected.clone();actual[0,0,0,0]=1e-3
    with pytest.raises(AssertionError):m.parity(actual,expected)

def test_nonfinite_and_changed_predictions_are_rejected():
    a=torch.tensor([[[[0.]],[[1.]]]])
    bad=a.clone();bad[0,0,0,0]=float('nan')
    with pytest.raises(FloatingPointError):m.parity(bad,a)
    expected=torch.tensor([[[[0.]],[[1e-6]]]])
    actual=torch.tensor([[[[1e-6]],[[0.]]]])
    with pytest.raises(AssertionError,match='decisions'):m.parity(actual,expected)
