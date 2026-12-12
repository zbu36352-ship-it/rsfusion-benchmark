import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def verify_fingerprints(cfg):
    if not cfg.get('data_fingerprint_manifest'):
        return 'NOT_CONFIGURED'
    raw=Path(cfg['data_fingerprint_manifest']).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=cfg['data_fingerprint_sha256']:
        raise ValueError('Data fingerprint manifest changed')
    expected=json.loads(raw)['files']
    used={r[k] for manifest in cfg['manifests'].values() for r in read_manifest(manifest) for k in ('opt','sar','label')}
    if used!=set(expected):raise ValueError('Data fingerprint files do not match manifests')
    for filename,record in expected.items():
        if hashlib.sha256(Path(filename).read_bytes()).hexdigest()!=record['sha256']:
            raise ValueError(f'Dataset content changed: {filename}')
    return 'VERIFIED'


def read_manifest(path):
    path = Path(path).resolve()
    with path.open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if not rows or not {'id', 'opt', 'sar', 'label', 'scene'}.issubset(rows[0]):
        raise ValueError(f'{path}: require id,opt,sar,label,scene columns and nonempty data')
    for row in rows:
        for key in ('opt', 'sar', 'label'):
            p = Path(row[key])
            row[key] = str((path.parent / p).resolve() if not p.is_absolute() else p.resolve())
            if not Path(row[key]).is_file():
                raise FileNotFoundError(row[key])
    return rows


def audit_splits(paths, strict_scene=True):
    rows = {split: read_manifest(p) for split, p in paths.items()}
    seen_ids, seen_paths, seen_scenes = {}, {}, {}
    missing_scene = False
    for split, samples in rows.items():
        for r in samples:
            if r['id'] in seen_ids:
                raise ValueError(f'Duplicate sample id {r["id"]}: {seen_ids[r["id"]]} / {split}')
            seen_ids[r['id']] = split
            for key in ('opt', 'sar', 'label'):
                keypath = (key, r[key])
                if keypath in seen_paths:
                    raise ValueError(f'Reused sample file: {r[key]}')
                seen_paths[keypath] = split
            scene = r['scene'].strip()
            if not scene:
                missing_scene = True
            elif scene in seen_scenes and seen_scenes[scene] != split:
                raise ValueError(f'Scene leakage: {scene} crosses {seen_scenes[scene]} / {split}')
            else:
                seen_scenes[scene] = split
    if missing_scene and strict_scene:
        raise ValueError('Missing original scene IDs. Populate scene column, or explicitly set strict_scene:false for a protocol with UNVERIFIED spatial independence.')
    return {'counts': {s: len(v) for s, v in rows.items()}, 'scene_status': 'UNVERIFIED' if missing_scene else 'DISJOINT_PROVIDED_SCENE_IDS',
            'manifest_sha256': {s: hashlib.sha256(Path(p).read_bytes()).hexdigest() for s, p in paths.items()}}


def read_image(path):
    if Path(path).suffix.lower() in {'.tif', '.tiff'}:
        import tifffile
        image = tifffile.imread(path)
    else:
        image = np.asarray(Image.open(path))
    if image.ndim == 2:
        image = image[..., None]
    if image.ndim != 3:
        raise ValueError(f'Expected HWC image, got {image.shape}: {path}')
    return image


class PairedDataset(Dataset):
    def __init__(self, manifest, cfg, train=False):
        self.rows, self.cfg, self.train = read_manifest(manifest), cfg, train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row, cfg = self.rows[index], self.cfg
        opt, sar, label = (read_image(row[k]) for k in ('opt', 'sar', 'label'))
        if label.shape[-1] != 1:
            raise ValueError('Color labels must be explicitly converted; no implicit color/index guessing')
        label = label[..., 0].astype(np.int64)
        if opt.shape[:2] != sar.shape[:2] or label.shape != opt.shape[:2]:
            raise ValueError(f'Unaligned dimensions: {row["id"]}')
        for key, image in (('opt', opt), ('sar', sar)):
            if image.shape[-1] != cfg[key + '_channels']:
                raise ValueError(f'{row["id"]} {key} has {image.shape[-1]} channels; expected {cfg[key + "_channels"]}. Do not replicate SAR silently.')
        mapping = cfg.get('label_map')
        if mapping is None:
            raise ValueError('An explicit label_map is required')
        mapped = np.full(label.shape, -1, dtype=np.int64)
        for raw, target in mapping.items():
            mapped[label == int(raw)] = int(target)
        if (mapped < 0).any():
            raise ValueError(f'Unmapped labels {np.unique(label[mapped < 0])}: {row["id"]}')
        label = mapped
        valid = label != 255
        if ((label[valid] < 0) | (label[valid] >= cfg['classes'])).any():
            raise ValueError('label_map target out of bounds')
        crop = cfg.get('train_crop') if self.train else None
        if crop:
            h, w = label.shape
            if min(h, w) < crop:
                raise ValueError('Crop exceeds native sample size')
            top = torch.randint(h - crop + 1, ()).item()
            left = torch.randint(w - crop + 1, ()).item()
            sl = np.s_[top:top + crop, left:left + crop]
            opt, sar, label = opt[sl], sar[sl], label[sl]
        if self.train:
            for axis in (0, 1):
                if torch.rand(()).item() < .5:
                    opt, sar, label = (np.flip(x, axis) for x in (opt, sar, label))
        tensors = []
        for key, image in (('opt', opt), ('sar', sar)):
            norm = cfg['normalization'][key]
            x = torch.from_numpy(np.array(image.transpose(2, 0, 1), copy=True, order='C')).float()
            scale = float(norm['scale'])
            mean, std = (torch.tensor(norm[k], dtype=torch.float32)[:, None, None] for k in ('mean', 'std'))
            if scale <= 0 or (std <= 0).any() or len(mean) != len(x) or len(std) != len(x):
                raise ValueError('Invalid explicit normalization')
            x = (x / scale - mean) / std
            if not torch.isfinite(x).all():
                raise ValueError('Nonfinite input')
            tensors.append(x)
        return *tensors, torch.from_numpy(np.ascontiguousarray(label)), row['id']


class SyntheticDataset(Dataset):
    def __init__(self, cfg, n=8):
        self.cfg, self.n = cfg, n
    def __len__(self):
        return self.n
    def __getitem__(self, i):
        g = torch.Generator().manual_seed(i + 123)
        c, h = self.cfg, self.cfg.get('train_crop', 64)
        return torch.randn(c['opt_channels'], h, h, generator=g), torch.randn(c['sar_channels'], h, h, generator=g), torch.randint(c['classes'], (h, h), generator=g), str(i)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
