"""Regression checks for audited Potsdam semantics, extent and statistics."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('potsdam_prepare',ROOT/'tools'/'prepare_potsdam_aamante.py')
p=importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)


def test_real_class_zero_preserved_boundary_ignored_and_rgb_reordered():
    optical=np.zeros((1,7,4),np.uint8)
    optical[:]=[11,22,33,44]  # B,R,G,IR
    height=np.arange(7,dtype=np.uint8)[None]
    label=np.arange(7,dtype=np.uint8)[None]
    rgb,ndsm,mapped=p.convert_arrays(optical,height,label)
    assert rgb[0,0].tolist()==[22,33,11]
    assert mapped.tolist()==[[5,0,1,2,3,4,255]]
    np.testing.assert_array_equal(ndsm,height)
    label[0,0]=7
    with pytest.raises(ValueError,match='Unknown upstream labels'):
        p.convert_arrays(optical,height,label)


def test_nondisible_test_extent_is_covered_once_and_padding_ignored():
    label=np.arange(35,dtype=np.uint8).reshape(5,7)%6
    rgb=np.repeat(label[...,None],3,axis=2)
    height=label.copy()
    seen=np.zeros_like(label,dtype=int)
    recovered=np.zeros_like(label)
    for top,left,a,b,t in p.test_tiles(rgb,height,label,size=4):
        h,w=min(4,5-top),min(4,7-left)
        seen[top:top+h,left:left+w]+=1
        recovered[top:top+h,left:left+w]=t[:h,:w]
        mask=np.ones((4,4),bool);mask[:h,:w]=False
        assert np.all(t[mask]==255)
        np.testing.assert_array_equal(a[:h,:w,0],t[:h,:w])
    assert np.all(seen==1)
    np.testing.assert_array_equal(recovered,label)


def test_statistics_exclude_only_explicit_synthetic_padding():
    stat=p.Moments(1)
    image=np.array([[0,255],[0,0]],np.uint8)
    mask=np.array([[True,True],[False,False]])
    stat.add(image,mask)
    result=stat.result()
    assert stat.count==2
    np.testing.assert_allclose(result['mean'],[.5])
    np.testing.assert_allclose(result['std'],[.5])
