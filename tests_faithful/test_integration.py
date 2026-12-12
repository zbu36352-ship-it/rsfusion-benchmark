"""Independent tests of faithful model contracts and MFT source behavior."""
import copy
import hashlib
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from rsbench_faithful.model import FaithfulModel, validate_config
from rsbench_m.pyramid import mft_source


def config(method='phf_full_r18'):
    result = dict(protocol_version='FAITHFUL_FUSION_R18_V1', method=method,
                  backbone='resnet18', classes=3, task='segmentation',
                  label_scope='all_valid_pixels', head='paper_specific',
                  purpose='graph_check', loss_group='structure_ce',
                  training_group='full', seed=2026, init_seed=2026,
                  train_crop=64, mechanism={'image_size': 64})
    if method == 'mft_patch_r18':
        result.update(task='patch_classification', label_scope='sampled_query_centers',
                      query_sampling={'train_queries_per_tile': 3, 'eval_stride': 4,
                                      'padding': 'replicate', 'split_context': 'within_manifest_tile_only'})
    return result


@pytest.mark.parametrize('changes', [
    {'head': 'FPN64'}, {'backbone': 'swin_t'}, {'protocol_version': 'SHARED_BACKBONE_MECHANISM_V1'},
    {'task': 'patch_classification'}, {'label_scope': 'patch_center'}, {'train_crop': 128},
    {'purpose': 'benchmark'}, {'loss_group': 'mechanism_regularized'},
    {'mechanism': {'image_size': 64, 'heads': 8}}, {'mechanism': {'image_size': 63}},
    {'extra_external_encoder': True},
])
def test_rejects_implicit_legacy_contracts(changes):
    cfg = config(); cfg.update(changes)
    with pytest.raises(ValueError): validate_config(cfg)


@pytest.mark.parametrize('method', ['cmf_full_r18', 'phf_full_r18', 'mft_patch_r18'])
def test_graph_task_loss_gradients_and_frozen_encoder_state(method):
    torch.set_num_threads(2)
    cfg = config(method); cfg['training_group'] = 'frozen'
    model = FaithfulModel(cfg)
    assert not model.encoders.training
    assert not any(p.requires_grad for p in model.encoders.parameters())
    assert not any(type(m).__name__ == 'FPN64' for m in model.modules())
    x = torch.randn(2, 3, 64, 64); y = torch.randn(2, 1, 64, 64)
    logits = model(x, y)
    expected = (2, 3) if method.startswith('mft') else (2, 3, 64, 64)
    assert logits.shape == expected
    labels = torch.randint(0, 3, (2,) if logits.ndim == 2 else (2, 64, 64))
    loss = model.loss_from_logits(logits, labels); loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.fusion.parameters())
    assert all(p.grad is None for p in model.encoders.parameters())
    assert not model.encoders.training
    ignored = model.loss_from_logits(logits, torch.full_like(labels, 255))
    assert ignored.item() == 0 and ignored.requires_grad


def test_loaded_backbone_tensors_survive_fusion_construction_exactly():
    torch.set_num_threads(2)
    path = Path('/root/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth')
    if not path.is_file(): pytest.skip('Pinned actual backbone resource unavailable')
    record = {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    cfg = config('cmf_full_r18'); cfg.update(purpose='benchmark', backbone_checkpoint=record)
    model = FaithfulModel(cfg)
    source = torch.load(path, map_location='cpu', weights_only=True)
    for stream in ['opt', 'sar']:
        host = getattr(model.encoders, stream)
        for key, tensor in host.state_dict().items():
            if key.startswith('stem.0.'):
                original = source[key.replace('stem.0.', 'conv1.')]
                if stream == 'sar' and key.endswith('weight'): original = original.sum(1, keepdim=True)
            elif key.startswith('stem.1.'):
                source_key = key.replace('stem.1.', 'bn1.')
                original = source.get(source_key, torch.zeros_like(tensor)) if key.endswith('num_batches_tracked') else source[source_key]
            elif key.startswith('stages.'):
                _, stage, rest = key.split('.', 2)
                source_key = 'layer' + str(int(stage) + 1) + '.' + rest
                original = source.get(source_key, torch.zeros_like(tensor)) if key.endswith('num_batches_tracked') else source[source_key]
            else: raise AssertionError('Unexpected standard host state: ' + key)
            torch.testing.assert_close(tensor, original, rtol=0, atol=0)


class _ReturnFeature(nn.Module):
    def __init__(self, tensor):
        super().__init__(); self.tensor = tensor
    def forward(self, _): return self.tensor


def test_mft_fusion_matches_notebook_forward_and_gradients():
    """Replace both native extraction stems only, compare its untouched forward."""
    torch.set_num_threads(2)
    model = FaithfulModel(config('mft_patch_r18')).eval()
    adapted = model.fusion
    source = mft_source().MFT(16, 9, 1, 3, False).eval()
    # Both graphs consume the same 64D fusion-interface features. The native
    # forward retains its 11x11 reshape; native HSI extraction is out of scope.
    for name in ['token_wA', 'token_wV', 'token_wA_L', 'token_wV_L', 'position_embeddings']:
        getattr(source, name).data.copy_(getattr(adapted.query, name))
    source.ca.load_state_dict(adapted.query.ca.state_dict(), strict=True)
    source.out3.load_state_dict(adapted.classifier.state_dict(), strict=True)
    adapted.query.optical_project = nn.Identity(); adapted.query.sar_project = nn.Identity()
    a = torch.randn(2, 64, 11, 11, requires_grad=True)
    b = torch.randn(2, 64, 11, 11, requires_grad=True)
    aa = a.detach().clone().requires_grad_(); bb = b.detach().clone().requires_grad_()
    source.conv5 = nn.Identity(); source.conv6 = _ReturnFeature(aa); source.lidarConv = nn.Identity()
    expected = source(torch.zeros(2, 9, 11, 11), bb)
    actual = adapted.classifier(adapted.query.classification_readout([a] * 4, [b] * 4))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.square().mean().backward(); expected.square().mean().backward()
    torch.testing.assert_close(a.grad, aa.grad, rtol=0, atol=0)
    torch.testing.assert_close(b.grad, bb.grad, rtol=0, atol=0)
    assert a.grad.abs().sum() > 0 and b.grad.abs().sum() > 0
    assert adapted.classifier.in_features == 64
    assert isinstance(adapted.query.cls_project, nn.Identity)


def test_mft_dense_sliding_matches_independent_patches_without_broadcast():
    torch.set_num_threads(2)
    patch = FaithfulModel(config('mft_patch_r18')).eval()
    cfg = config('mft_sliding_r18'); cfg['mechanism']['query_chunk_size'] = 2
    sliding = FaithfulModel(cfg).eval(); sliding.load_state_dict(patch.state_dict(), strict=True)
    a = torch.randn(1, 3, 2, 3); b = torch.randn(1, 1, 2, 3)
    pa = F.pad(a, (32, 31, 32, 31), mode='replicate')
    pb = F.pad(b, (32, 31, 32, 31), mode='replicate')
    with torch.no_grad():
        result = sliding(a, b)
        values = [patch(pa[..., y:y+64, x:x+64], pb[..., y:y+64, x:x+64])
                  for y in range(2) for x in range(3)]
    expected = torch.cat(values).T.reshape(1, 3, 2, 3)
    torch.testing.assert_close(result, expected, rtol=2e-5, atol=2e-6)
    assert (result[..., 0, 0] - result[..., 1, 2]).abs().sum() > 0
    sliding.train()
    with pytest.raises(ValueError, match='inference-only'): sliding(a, b)


def test_mft_requires_registered_query_sampling_and_noncollapsed_patch():
    cfg = config('mft_patch_r18'); cfg.pop('query_sampling')
    with pytest.raises(ValueError, match='sampling'): validate_config(cfg)
    cfg = config('mft_patch_r18'); cfg['mechanism']['query_patch_size'] = 11
    with pytest.raises(ValueError, match='Nondegenerate'): FaithfulModel(cfg)


@pytest.mark.parametrize('flag', ['feedback','fusion_stages','loss'])
def test_false_legacy_switch_is_not_silently_ignored(flag):
    cfg=config('phf_full_r18');cfg[flag]=False
    with pytest.raises(ValueError,match='Legacy'):validate_config(cfg)

def test_query_context_must_match_registered_patch_size():
    cfg=config('mft_patch_r18');cfg['mechanism']['query_patch_size']=128
    with pytest.raises(ValueError,match='query_patch_size'):validate_config(cfg)
