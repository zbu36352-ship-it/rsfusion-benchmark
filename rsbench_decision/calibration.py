"""Label-only training prior; never inspect validation/test for calibration."""
import hashlib
from pathlib import Path
import numpy as np
from rsbench.data import read_manifest, read_image


def estimate_prior(cfg, smoothing=1.0):
    if smoothing <= 0:
        raise ValueError('Positive Laplace smoothing is required')
    manifest = Path(cfg['manifests']['train'])
    rows = read_manifest(manifest)
    counts = np.zeros(cfg['classes'], dtype=np.int64)
    labels = {}
    mapping = cfg['label_map']
    for row in rows:
        path = Path(row['label'])
        image = read_image(path)
        if image.shape[-1] != 1:
            raise ValueError('Prior requires indexed labels')
        raw = image[..., 0]
        mapped = np.full(raw.shape, -1, dtype=np.int64)
        for key, value in mapping.items():
            mapped[raw == int(key)] = int(value)
        if (mapped < 0).any():
            raise ValueError('Unmapped label during train prior estimation')
        valid = mapped[mapped != 255]
        if ((valid < 0) | (valid >= cfg['classes'])).any():
            raise ValueError('Class outside range during prior estimation')
        counts += np.bincount(valid, minlength=cfg['classes'])
        labels[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    if counts.sum() == 0:
        raise ValueError('Training labels contain no valid pixels')
    prior = (counts + smoothing) / (counts.sum() + cfg['classes'] * smoothing)
    return dict(status='TRAIN_LABELS_ONLY', prior=prior.tolist(), counts=counts.tolist(),
                smoothing=smoothing, source_split='train',
                manifest=str(manifest), manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                label_files_sha256=labels, class_names=cfg.get('class_names'),
                conditional_policy='identity: aligned common-class targets; not a learned EM mapping')
