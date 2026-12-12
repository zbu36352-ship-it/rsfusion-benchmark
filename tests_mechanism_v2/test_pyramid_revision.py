"""Audit regression checks: source operators and declared topology subsets."""
import copy
import pytest
import torch
from rsbench_mechanism_v2.pyramid import build_pyramid, PHFAMF, PHFAMFGRU, CMFMS4, CMFCrossMS4
from rsbench_m.pyramid import cmf_source, phf_source

torch.set_num_threads(2)
WIDTHS = (16, 32, 64, 128)


def features(widths=WIDTHS, side=32):
    return [torch.randn(2, c, side // 2**i, side // 2**i, requires_grad=True)
            for i, c in enumerate(widths)]


def run_stages(model, a, b):
    aa, bb, zz = [], [], []
    for i, (x, y) in enumerate(zip(a, b)):
        x, y, z = model.after_stage(i, x, y)
        aa.append(x); bb.append(y); zz.append(z)
    return aa, bb, zz


def test_phf_amf_only_is_exact_author_se_and_amf_with_input_gradients():
    model = PHFAMF(WIDTHS, {}).eval()
    author = phf_source()
    a, b = features(), features()
    ar = [x.detach().clone().requires_grad_() for x in a]
    br = [x.detach().clone().requires_grad_() for x in b]
    aa, bb, z = run_stages(model, a, b)
    expected = []
    for i, c in enumerate(WIDTHS):
        se_a, se_b, amf = author.SEBlock(c,4).eval(), author.SEBlock(c,4).eval(), author.NormInteraction(c).eval()
        se_a.load_state_dict(model.se_opt[i].state_dict())
        se_b.load_state_dict(model.se_sar[i].state_dict())
        amf.load_state_dict(model.amf[i].state_dict())
        xa, xb = se_a(ar[i]), se_b(br[i])
        torch.testing.assert_close(aa[i], xa, rtol=0, atol=0)
        torch.testing.assert_close(bb[i], xb, rtol=0, atol=0)
        expected.append(amf(xa, xb))
    actual = model.readout(aa, bb, z)
    assert all(x is y for x,y in zip(actual,z))
    for x, y in zip(actual, expected):
        torch.testing.assert_close(x, y, rtol=0, atol=0)
    sum(x.square().mean() for x in actual).backward()
    sum(x.square().mean() for x in expected).backward()
    for x, y in zip(a+b, ar+br):
        torch.testing.assert_close(x.grad, y.grad, rtol=0, atol=0)
    assert not hasattr(model, 'top') and not hasattr(model, 'gru')
    assert model.metadata['repeated_top_down_decoding'] is False


def test_phf_control_preserves_full_package_se_feedback_and_amf():
    full = PHFAMFGRU(WIDTHS, {}).eval()
    control = PHFAMF(WIDTHS, {}).eval()
    shared = {k:v for k,v in full.state_dict().items() if k.startswith(('se_opt.', 'se_sar.', 'amf.'))}
    control.load_state_dict(shared, strict=True)
    a, b = features(), features()
    for expected, actual in zip(run_stages(full,a,b),run_stages(control,a,b)):
        for x,y in zip(expected,actual):
            torch.testing.assert_close(x,y,rtol=0,atol=0)
    assert sum(p.numel() for p in control.parameters()) < sum(p.numel() for p in full.parameters())
    assert full.metadata['repeated_top_down_decoding'] is True
    assert full.metadata['comparison_scope'] == 'fusion_decoder_package'


def test_cmf_cross_only_matches_unmodified_author_cross_outputs_and_gradients():
    widths = (64, 128, 256, 512)
    model = CMFCrossMS4(widths, {'image_size':128}).eval()
    author = cmf_source()
    cfg = author.config.get_CTranS_config()
    reference = author.ChannelTransformer_cross(cfg, False, 32, list(widths), [8,4,2,1]).eval()
    reference.load_state_dict(model.cross.state_dict(), strict=True)
    a, b = features(widths), features(widths)
    ar = [x.detach().clone().requires_grad_() for x in a]
    br = [x.detach().clone().requires_grad_() for x in b]
    actual = model.readout(a,b,[])
    expected = reference(*ar,*br)[:4]
    for x,y in zip(actual,expected):
        torch.testing.assert_close(x,y,rtol=0,atol=0)
    sum(x.square().mean() for x in actual).backward()
    sum(x.square().mean() for x in expected).backward()
    for x,y in zip(a+b,ar+br):
        torch.testing.assert_close(x.grad,y.grad,rtol=0,atol=0)
    assert not hasattr(model, 'self_attention')


def test_cmf_full_preserves_cross_then_self_and_cross_control_common_weights():
    full = CMFMS4(WIDTHS, {'image_size':128}).eval()
    control = CMFCrossMS4(WIDTHS, {'image_size':128}).eval()
    control.cross.load_state_dict(full.cross.state_dict(), strict=True)
    a,b = features(),features()
    cross = control.readout(a,b,[])
    expected = full.self_attention(*cross)[:4]
    actual = full.readout(a,b,[])
    for x,y in zip(actual,expected):
        torch.testing.assert_close(x,y,rtol=0,atol=0)
    assert sum(p.numel() for p in control.parameters()) < sum(p.numel() for p in full.parameters())
    assert full.metadata['native_image256_grid'] == 16
    assert full.metadata['shared_host_image256_grid'] == 8
    assert full.metadata['comparison_scope'] == 'four_scale_operator_subset_not_complete_CMFNet'
    assert 'native decoder skips combining raw and transformed features' in full.metadata['omitted']
    assert full.metadata['self_layers'] == 4 and control.metadata['self_layers'] == 0


@pytest.mark.parametrize('method,cls', [('phf_amf',PHFAMF), ('cmf_cross_ms4',CMFCrossMS4)])
def test_factory_registers_new_paired_controls(method,cls):
    assert isinstance(build_pyramid(method,WIDTHS,{'image_size':128}),cls)


@pytest.mark.parametrize('method', ['cmf_ms4', 'phf_amf_iconvgru'])
def test_existing_full_packages_keep_v1_operator_outputs_and_gradients(method):
    from rsbench_mechanism.pyramid import build_pyramid as build_v1
    v1 = build_v1(method, WIDTHS, {'image_size':128}).eval()
    v2 = build_pyramid(method, WIDTHS, {'image_size':128}).eval()
    v2.load_state_dict(v1.state_dict(), strict=True)
    a,b = features(),features()
    ar = [x.detach().clone().requires_grad_() for x in a]
    br = [x.detach().clone().requires_grad_() for x in b]
    aa,bb,zz = run_stages(v1,a,b)
    xa,xb,xz = run_stages(v2,ar,br)
    original, revised = v1.readout(aa,bb,zz),v2.readout(xa,xb,xz)
    for x,y in zip(original,revised):
        torch.testing.assert_close(x,y,rtol=0,atol=0)
    sum(x.square().mean() for x in original).backward()
    sum(x.square().mean() for x in revised).backward()
    for x,y in zip(a+b,ar+br):
        torch.testing.assert_close(x.grad,y.grad,rtol=0,atol=0)


@pytest.mark.parametrize('full_cls,control_cls,prefixes', [
    (PHFAMFGRU, PHFAMF, ('se_opt.', 'se_sar.', 'amf.')),
    (CMFMS4, CMFCrossMS4, ('cross.',)),
])
def test_paired_ablation_shared_initialization_exact_without_state_copy(full_cls,control_cls,prefixes):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(2026)
        full = full_cls(WIDTHS, {'image_size':128})
        torch.random.default_generator.manual_seed(2026)
        control = control_cls(WIDTHS, {'image_size':128})
    full_shared = {k:v for k,v in full.state_dict().items() if k.startswith(prefixes)}
    control_shared = {k:v for k,v in control.state_dict().items() if k.startswith(prefixes)}
    assert full_shared.keys() == control_shared.keys()
    assert full_shared
    for name, value in full_shared.items():
        torch.testing.assert_close(value,control_shared[name],rtol=0,atol=0)
