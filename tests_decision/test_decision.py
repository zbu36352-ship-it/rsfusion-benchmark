import ast
import copy
import csv
import itertools
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Iterable

import numpy as np
from PIL import Image
import pytest
import torch
from torch.nn import functional as F

from rsbench_decision.efn import fuse_alpha, reciprocal_loss, evidence_from_logits
from rsbench_decision.df_fcn import PosteriorFusion
from rsbench_decision.model import DecisionBenchmarkModel
from rsbench_decision.provenance import ROOT, verify_sources
from rsbench_decision.calibration import estimate_prior
from rsbench_decision import engine


def _author_functions():
    path = ROOT / 'third_party_decision/efn/evidential_fusion.py'
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'EFN')
    fusion = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == 'Evidence_fusion')
    loss = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'reciprocal_Loss')
    namespace = dict(torch=torch, F=F)
    exec(compile(ast.Module(body=[fusion, loss], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['Evidence_fusion'], namespace['reciprocal_Loss']


def _flat(value):
    return value.permute(0, 2, 3, 1).reshape(-1, value.shape[1])


def test_pinned_sources_unchanged():
    assert len(verify_sources()['sources']) == 2


@pytest.mark.parametrize('classes', [2, 6, 7])
def test_efn_matches_author_outputs_losses_and_gradients(classes):
    torch.manual_seed(10)
    original_fusion, original_loss = _author_functions()
    a = (1.2 + torch.rand(2, classes, 3, 4, dtype=torch.float64)).requires_grad_()
    b = (1.2 + torch.rand_like(a)).requires_grad_()
    expected = original_fusion(SimpleNamespace(classes=classes), {0: _flat(a), 1: _flat(b)})
    actual = fuse_alpha(a, b)
    torch.testing.assert_close(_flat(actual), expected, atol=1e-10, rtol=1e-10)
    y = torch.randint(classes, (2, 3, 4))
    y[0, 0, 0] = 255
    valid = y.reshape(-1) != 255
    ref_loss = original_loss(y.reshape(-1)[valid], expected[valid], classes).mean()
    new_loss = reciprocal_loss(actual, y)
    torch.testing.assert_close(new_loss, ref_loss, atol=1e-10, rtol=1e-10)
    reference_grad = torch.autograd.grad(ref_loss, (a, b), retain_graph=True)
    new_grad = torch.autograd.grad(new_loss, (a, b))
    for observed, reference in zip(new_grad, reference_grad):
        torch.testing.assert_close(observed, reference, atol=1e-10, rtol=1e-9)


def test_efn_symmetry_permutation_and_zero_evidence_extension():
    a, b = 1 + torch.rand(2, 6, 4, 5), 1 + torch.rand(2, 6, 4, 5)
    torch.testing.assert_close(fuse_alpha(a, b), fuse_alpha(b, a))
    perm = torch.tensor([4, 2, 0, 5, 1, 3])
    torch.testing.assert_close(fuse_alpha(a[:, perm], b[:, perm]), fuse_alpha(a, b)[:, perm])
    assert torch.equal(fuse_alpha(torch.ones_like(a), torch.ones_like(b)), torch.ones_like(a))


def test_extreme_evidence_and_all_ignore_are_finite():
    z = torch.tensor([-10000., 10000., 0., -40., 40., 1.]).reshape(1, 6, 1, 1).requires_grad_()
    alpha = fuse_alpha(evidence_from_logits(z), evidence_from_logits(-z))
    loss = reciprocal_loss(alpha, torch.tensor([[[1]]]))
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(z.grad).all()
    zero = reciprocal_loss(alpha, torch.full((1, 1, 1), 255))
    assert zero.item() == 0 and zero.requires_grad


def test_single_zero_evidence_boundary_is_explicit_finite_extension():
    vacuum = torch.ones(1, 6, 2, 2)
    other = 1 + torch.rand_like(vacuum)
    result = fuse_alpha(vacuum, other)
    assert torch.isfinite(result).all()
    assert not torch.equal(result, vacuum)
    torch.testing.assert_close(result, fuse_alpha(other, vacuum))


def _author_df():
    base = ROOT / 'third_party_decision/df_fcn/src'
    funcs = []
    for filename, names in [('utils.py', {'sliding_window', 'count_sliding_window', 'grouper'}),
                            ('fusion_method1.py', {'pixelwise_prob_fus_EM'})]:
        funcs += [node for node in ast.parse((base / filename).read_text()).body
                  if isinstance(node, ast.FunctionDef) and node.name in names]
    scope = dict(np=np, itertools=itertools, Iterable=Iterable, WINDOW_SIZE=(1, 1), BATCH_SIZE=2,
                 tqdm=lambda iterator, **kwargs: iterator)
    exec(compile(ast.Module(body=funcs, type_ignores=[]), '<pinned-author-df>', 'exec'), scope)
    return scope['pixelwise_prob_fus_EM']


@pytest.mark.parametrize('classes', [2, 6, 7])
def test_df_matches_author_pixelwise_rule(classes):
    torch.manual_seed(9)
    prior = torch.arange(1, classes + 1).float()
    fusion = PosteriorFusion(classes, prior=prior)
    p, q = torch.randn(1, classes, 3, 4).softmax(1), torch.randn(1, classes, 3, 4).softmax(1)
    observed = fusion.from_probabilities(p, q)
    expected = _author_df()(posterior_sentinel=q[0].permute(1, 2, 0).numpy(),
                           drone_posteriors=p[0].permute(1, 2, 0).numpy(),
                           drone_prior=fusion.prior.numpy(), cond_prob_mat=np.eye(classes),
                           stride=1, batch_size=2, window_size=(1, 1), sentinel_scale=1)[0]
    np.testing.assert_array_equal(observed.argmax(1)[0].numpy(), expected)
    ref = (p.double().log() + q.double().log() - fusion.prior.double()[None, :, None, None].log()).log_softmax(1)
    torch.testing.assert_close(observed.double(), ref, atol=2e-6, rtol=1e-6)


def test_df_identity_properties_and_prior_guard():
    classes = 6
    fusion = PosteriorFusion(classes)
    p, q = torch.randn(2, classes, 3, 4).softmax(1), torch.randn(2, classes, 3, 4).softmax(1)
    with pytest.raises(RuntimeError, match='train-only'):
        fusion.from_probabilities(p, q)
    fusion.set_prior(torch.ones(classes))
    product = p * q
    torch.testing.assert_close(fusion.from_probabilities(p, q).exp(), product / product.sum(1, keepdim=True))
    prior = torch.arange(1, classes + 1).float()
    fusion.set_prior(prior)
    common_prior = fusion.prior[None, :, None, None].expand_as(p)
    torch.testing.assert_close(fusion.from_probabilities(p, common_prior).exp(), p)
    torch.testing.assert_close(fusion.from_probabilities(p, q), fusion.from_probabilities(q, p))
    with pytest.raises(ValueError, match='columns'):
        PosteriorFusion(classes, conditional=(2 * torch.eye(classes)).tolist())
    restored = PosteriorFusion(classes)
    restored.load_state_dict(fusion.state_dict())
    torch.testing.assert_close(restored.from_probabilities(p, q), fusion.from_probabilities(p, q))


def cfg(method):
    return dict(method=method, classes=6, opt_channels=3, sar_channels=1, pretrained=False,
                seed=2026, init_seed=2026, backbone='resnet18', fusion_stages=[], feedback=False,
                epochs=2, batch_size=2, train_crop=32, synthetic_samples=2, workers=0,
                persistent_workers=False, lr=1e-4, weight_decay=.01, amp=False,
                manifests=dict(train='unused_train', val='unused_val', test='unused_test'))


@pytest.mark.parametrize('method', ['efn', 'df_fcn'])
def test_real_resnet_branches_independent_and_backward(method):
    model = DecisionBenchmarkModel(cfg(method)).train()
    if method == 'df_fcn':
        model.fusion.set_prior([1.] * 6)
    opt = torch.randn(2, 3, 32, 32, requires_grad=True)
    sar = torch.randn(2, 1, 32, 32, requires_grad=True)
    opt_z, sar_z = model.branch_logits(opt, sar)
    assert torch.autograd.grad(opt_z.sum(), sar, allow_unused=True, retain_graph=True)[0] is None
    assert torch.autograd.grad(sar_z.sum(), opt, allow_unused=True, retain_graph=True)[0] is None
    output = model(opt, sar)
    assert output.shape == (2, 6, 32, 32)
    torch.testing.assert_close(output.exp().sum(1), torch.ones(2, 32, 32), atol=2e-6, rtol=1e-6)
    loss, parts = model.training_loss(torch.randint(6, (2, 32, 32)))
    if method == 'efn':
        gradients = torch.autograd.grad(parts['fused_reciprocal'], (model.opt_head.predict.weight,
                                        model.sar_head.predict.weight), retain_graph=True)
        assert all(torch.isfinite(g).all() and bool(g.abs().sum()) for g in gradients)
    loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
    assert not hasattr(model, 'fusions')
    model.eval()
    with torch.inference_mode():
        assert torch.isfinite(model(opt.detach(), sar.detach())).all()
    assert model._training_state is None


def test_initialization_matches_existing_late_logits():
    from rsbench.model import BenchmarkModel
    new = DecisionBenchmarkModel(cfg('efn'))
    old = BenchmarkModel(dict(cfg('efn'), method='late_logits', fusion_stages=[2]))
    for a, b in [(new.opt_encoder, old.opt_encoder), (new.sar_encoder, old.sar_encoder),
                 (new.opt_head, old.head), (new.sar_head, old.sar_head)]:
        for key, tensor in a.state_dict().items():
            assert torch.equal(tensor, b.state_dict()[key]), key


def test_prior_uses_train_labels_only_and_ignores_255(tmp_path):
    train_label = tmp_path / 'train.png'
    other_label = tmp_path / 'test.png'
    Image.fromarray(np.array([[0, 0], [1, 255]], dtype=np.uint8)).save(train_label)
    Image.fromarray(np.array([[2, 2], [2, 2]], dtype=np.uint8)).save(other_label)
    image = tmp_path / 'black.png'
    Image.fromarray(np.zeros((2, 2), dtype=np.uint8)).save(image)
    manifest = tmp_path / 'train.csv'
    with manifest.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=['id', 'opt', 'sar', 'label', 'scene'])
        writer.writeheader()
        writer.writerow(dict(id='a', opt=str(image), sar=str(image), label=str(train_label), scene='train'))
    config = dict(classes=3, manifests={'train': str(manifest), 'val': 'nonexistent', 'test': str(other_label)},
                  label_map={0: 0, 1: 1, 2: 2, 255: 255})
    first = estimate_prior(config)
    Image.fromarray(np.zeros((2, 2), dtype=np.uint8)).save(other_label)
    second = estimate_prior(config)
    assert first == second
    assert first['counts'] == [2, 1, 0]
    np.testing.assert_allclose(first['prior'], [3 / 6, 2 / 6, 1 / 6])


class TinyDecision(torch.nn.Module):
    """Exercise trainer checkpoint/RNG contracts without GB-sized optimizer files."""
    def __init__(self, config):
        super().__init__()
        self.cfg = config
        self.opt = torch.nn.Conv2d(3, config['classes'], 1)
        self.sar = torch.nn.Conv2d(1, config['classes'], 1)
        self.fusion = PosteriorFusion(config['classes'])
        self._training_state = None
    def forward(self, opt, sar):
        a, b = self.opt(opt), self.sar(sar)
        self._training_state = (a, b) if self.training else None
        return self.fusion(a, b)
    def training_loss(self, target):
        losses = [F.cross_entropy(z, target) for z in self._training_state]
        return sum(losses), dict(opt_ce=losses[0], sar_ce=losses[1])
    def specification(self):
        return dict(track='SYNTHETIC_TEST_ONLY')


def test_epoch_resume_and_single_final_test(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, 'DecisionBenchmarkModel', TinyDecision)
    config = cfg('df_fcn')
    full, split = tmp_path / 'full', tmp_path / 'split'
    engine.train(config, full, synthetic=True)
    engine.train(config, split, synthetic=True, stop_after_epoch=1)
    assert not (split / 'test_metrics.json').exists()
    engine.train(config, split, synthetic=True, resume=split / 'last.pt')
    a = torch.load(full / 'last.pt', weights_only=False)
    b = torch.load(split / 'last.pt', weights_only=False)
    for name, tensor in a['model'].items():
        assert torch.equal(tensor, b['model'][name]), name
    assert a['scheduler'] == b['scheduler']
    for x, y in zip(a['history'], b['history']):
        for key in ('loss', 'opt_ce', 'sar_ce', 'lr', 'val'):
            assert x[key] == y[key]
    assert json.loads((full / 'test_metrics.json').read_text()) == json.loads((split / 'test_metrics.json').read_text())
    assert not (split / 'paused.json').exists()
    with pytest.raises(ValueError, match='completed'):
        engine.train(config, split, synthetic=True, resume=split / 'last.pt')


def test_resume_rejects_config_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, 'DecisionBenchmarkModel', TinyDecision)
    config = cfg('df_fcn')
    output = tmp_path / 'pause'
    engine.train(config, output, synthetic=True, stop_after_epoch=1)
    with pytest.raises(ValueError, match='including total epochs'):
        engine.train(dict(config, epochs=3), output, synthetic=True, resume=output / 'last.pt')
