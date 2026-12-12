import copy
import csv
import json
import hashlib
from pathlib import Path
import numpy as np
import pytest
import torch
from PIL import Image

from rsbench.model import BenchmarkModel
from rsbench.fusion import Fusion
from rsbench.data import audit_splits, PairedDataset
from rsbench.data import read_manifest, verify_fingerprints
from rsbench.metrics import SegmentationMetrics

CFG = {'method': 'concat', 'classes': 7, 'opt_channels': 3, 'sar_channels': 1,
       'pretrained': False, 'seed': 2026, 'fusion_stages': [2]}
METHODS = ['rgb', 'sar', 'early_concat', 'add', 'mean', 'concat', 'aff', 'iaff', 'cmx', 'asanet', 'pad', 'late_logits']


@pytest.mark.parametrize('method', METHODS)
def test_shape_backward_and_active_parameters(method):
    cfg = dict(CFG, method=method)
    model = BenchmarkModel(cfg).train()
    a, b = torch.randn(2, 3, 64, 64), torch.randn(2, 1, 64, 64)
    output = model(a, b)
    assert output.shape == (2, 7, 64, 64)
    loss = output.square().mean() + model.aux_loss
    assert torch.isfinite(loss)
    loss.backward()
    # iAFF intentionally retains the author's unused second global branch.
    unused = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
    if method == 'iaff':
        assert unused and all('.global_att2.' in name for name in unused), unused
    else:
        assert not unused, unused


def test_same_backbone_and_head_initialization():
    a = BenchmarkModel(dict(CFG, method='concat'))
    b = BenchmarkModel(dict(CFG, method='cmx'))
    for part in ('opt_encoder', 'sar_encoder', 'head'):
        sa, sb = getattr(a, part).state_dict(), getattr(b, part).state_dict()
        assert all(torch.equal(sa[k], sb[k]) for k in sa)


def test_metrics_ignore_and_perfect_prediction():
    metric = SegmentationMetrics(2)
    y = torch.tensor([[[0, 1], [255, 0]]])
    logits = torch.tensor([[[[10., 0.], [0., 10.]], [[0., 10.], [10., 0.]]]])
    metric.update(logits, y)
    assert metric.compute()['mIoU'] == 1.
    assert metric.cm.sum() == 3


def manifest(tmp_path, name, ids):
    path = tmp_path / (name + '.csv')
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['id', 'opt', 'sar', 'label', 'scene'])
        writer.writeheader()
        for sample, scene in ids:
            for key, arr in [('opt', np.zeros((8, 8, 3), dtype=np.uint8)), ('sar', np.zeros((8, 8), dtype=np.uint8)), ('label', np.ones((8, 8), dtype=np.uint8))]:
                Image.fromarray(arr).save(tmp_path / f'{sample}_{key}.png')
            writer.writerow(dict(id=sample, scene=scene, **{key: f'{sample}_{key}.png' for key in ('opt', 'sar', 'label')}))
    return path


def test_scene_leakage_blocked(tmp_path):
    a = manifest(tmp_path, 'train', [('a', 'scene1')])
    b = manifest(tmp_path, 'test', [('b', 'scene1')])
    with pytest.raises(ValueError, match='Scene leakage'):
        audit_splits({'train': a, 'test': b})


def test_changed_dataset_content_is_blocked(tmp_path):
    m=manifest(tmp_path,'train',[('a','scene1')])
    paths=[r[k] for r in read_manifest(m) for k in ('opt','sar','label')]
    index=tmp_path/'fingerprints.json'
    index.write_text(json.dumps({'files':{p:{'sha256':hashlib.sha256(Path(p).read_bytes()).hexdigest()} for p in paths}}))
    cfg={'manifests':{'train':str(m)},'data_fingerprint_manifest':str(index),'data_fingerprint_sha256':hashlib.sha256(index.read_bytes()).hexdigest()}
    assert verify_fingerprints(cfg)=='VERIFIED'
    Image.fromarray(np.full((8,8),2,dtype=np.uint8)).save(paths[-1])
    with pytest.raises(ValueError,match='Dataset content changed'):
        verify_fingerprints(cfg)


def test_labels_explicitly_mapped_and_pairing(tmp_path):
    path = manifest(tmp_path, 'train', [('a', 'scene1')])
    cfg = dict(CFG, label_map={0: 255, 1: 0}, normalization={
        'opt': {'scale': 255, 'mean': [0, 0, 0], 'std': [1, 1, 1]},
        'sar': {'scale': 255, 'mean': [0], 'std': [1]}})
    opt, sar, target, _ = PairedDataset(path, cfg)[0]
    assert opt.shape == (3, 8, 8) and sar.shape == (1, 8, 8)
    assert target.max() == 0
    Image.fromarray(np.full((8, 8), 9, dtype=np.uint8)).save(tmp_path / 'a_label.png')
    with pytest.raises(ValueError, match='Unmapped'):
        PairedDataset(path, cfg)[0]


def test_augmentations_preserve_opt_sar_label_alignment(tmp_path):
    path = manifest(tmp_path, 'train', [('a', 'scene1')])
    grid = np.arange(64, dtype=np.uint8).reshape(8, 8)
    Image.fromarray(np.repeat(grid[..., None], 3, axis=2)).save(tmp_path / 'a_opt.png')
    Image.fromarray(grid).save(tmp_path / 'a_sar.png')
    Image.fromarray(grid).save(tmp_path / 'a_label.png')
    cfg = dict(CFG, classes=64, train_crop=4, label_map={i: i for i in range(64)}, normalization={
        'opt': {'scale': 1, 'mean': [0, 0, 0], 'std': [1, 1, 1]},
        'sar': {'scale': 1, 'mean': [0], 'std': [1]}})
    opt, sar, target, _ = PairedDataset(path, cfg, train=True)[0]
    assert torch.equal(opt[0], target.float())
    assert torch.equal(sar[0], target.float())


@pytest.mark.skipif(not torch.cuda.is_available(), reason='GPU unavailable')
@pytest.mark.parametrize('method', ['aff', 'iaff', 'cmx', 'asanet', 'pad'])
@pytest.mark.parametrize('size', [64, 256])
def test_cuda_amp_backward(method, size):
    model = BenchmarkModel(dict(CFG, method=method)).cuda().train()
    with torch.autocast('cuda'):
        out = model(torch.randn(2, 3, size, size, device='cuda'), torch.randn(2, 1, size, size, device='cuda'))
        loss = out.float().square().mean() + model.aux_loss
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
