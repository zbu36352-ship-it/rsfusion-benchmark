"""Explicit optional training additions; structure table always uses common CE."""
import torch


def m2_sobel(logits, target):
    from rsbench_m.specialized import _native_context, SOURCES, source_integrity
    import importlib
    report = source_integrity('m2dino')
    if report['failures']: raise RuntimeError('M2 loss source changed')
    with _native_context(SOURCES/'m2dino'/'src', ['m2dino']):
        klass = importlib.import_module('m2dino.losses').SobelBoundaryLoss
        # Fixed buffers, no learned parameters or extra optimizer state.
        criterion = klass(ignore_index=255).to(logits.device)
        return criterion(logits,target)
