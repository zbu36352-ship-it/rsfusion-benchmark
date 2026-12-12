"""Audit and prepare pinned aamante Potsdam for existing paired benchmarks.

No network access and no training. Source is read-only. Output directories must
be new; an incomplete run is retained for diagnosis rather than overwritten.
"""
import argparse
import copy
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
from PIL import Image
import tifffile
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REVISION = '8fb691e1390c6df407b2e5e5db0351cfb6b808f6'
VAL_SCENES = {'2_11', '4_11', '6_11', '6_9'}
MODALITIES = ('RGBIR', 'dsm_last', 'gt_no_boundary')
LABEL_LUT = np.array([5, 0, 1, 2, 3, 4, 255], dtype=np.uint8)
PROTOCOL = 'POTSDAM_AAMANTE_SCENE_HOLDOUT_V1'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)


def decode(raw):
    """Decode by magic bytes: extensions in upstream are not reliable."""
    if raw[:4] in (b'II*\x00', b'MM\x00*', b'II+\x00', b'MM\x00+'):
        return tifffile.imread(io.BytesIO(raw)), 'TIFF'
    with Image.open(io.BytesIO(raw)) as image:
        image.load()
        return np.array(image), image.format


def scene_id(stem):
    match = re.fullmatch(r'potsdam_(\d+_\d+)(?:_(\d+)_(\d+))?', stem)
    if not match:
        raise ValueError(f'Unrecognized original scene ID: {stem}')
    return match.group(1)


def convert_arrays(optical, height, labels):
    if optical.dtype != np.uint8 or height.dtype != np.uint8 or labels.dtype != np.uint8:
        raise ValueError('Expected upstream uint8 products')
    if optical.ndim != 3 or optical.shape[2] != 4:
        raise ValueError(f'Expected BRGIR HWC4, got {optical.shape}')
    if height.ndim != 2 or labels.ndim != 2 or optical.shape[:2] != height.shape or height.shape != labels.shape:
        raise ValueError('Unaligned shapes')
    if labels.max() > 6:
        raise ValueError(f'Unknown upstream labels {np.unique(labels)}')
    return np.ascontiguousarray(optical[..., [1, 2, 0]]), height.copy(), LABEL_LUT[labels]


def test_tiles(rgb, height, label, size=512):
    h, w = label.shape
    for top in range(0, h, size):
        for left in range(0, w, size):
            hh, ww = min(size, h - top), min(size, w - left)
            a = np.zeros((size, size, 3), np.uint8)
            b = np.zeros((size, size), np.uint8)
            t = np.full((size, size), 255, np.uint8)
            a[:hh, :ww] = rgb[top:top+hh, left:left+ww]
            b[:hh, :ww] = height[top:top+hh, left:left+ww]
            t[:hh, :ww] = label[top:top+hh, left:left+ww]
            yield top, left, a, b, t


class Moments:
    def __init__(self, channels):
        self.count = 0
        self.total = np.zeros(channels, np.float64)
        self.squared = np.zeros(channels, np.float64)

    def add(self, image, mask):
        if image.ndim == 2:
            image = image[..., None]
        values = image[mask].astype(np.float64) / 255.
        self.count += len(values)
        self.total += values.sum(axis=0)
        self.squared += (values * values).sum(axis=0)

    def result(self):
        if self.count == 0:
            raise ValueError('No training pixels for statistics')
        mean = self.total / self.count
        std = np.sqrt(np.maximum(self.squared / self.count - mean * mean, 0))
        if not np.all(std > 0):
            raise ValueError('Constant input channel')
        return {'scale': 255., 'mean': mean.tolist(), 'std': std.tolist()}


def audit_source(source, expected_index, report_dir):
    upstream = json.loads(expected_index.read_text())
    if upstream['sha'] != REVISION:
        raise ValueError('Frozen upstream inventory revision differs')
    expected = {x['rfilename'] for x in upstream['siblings'] if x['rfilename'].startswith('Potsdam/')}
    actual = {p.relative_to(source).as_posix() for p in (source/'Potsdam').rglob('*') if p.is_file()}
    if actual != expected:
        raise ValueError({'missing': sorted(expected-actual), 'unexpected': sorted(actual-expected)})
    groups = {}
    for split in ('all_train', 'val', 'test'):
        groups[split] = {}
        for key in MODALITIES:
            paths = sorted((source/'Potsdam'/split/key).iterdir())
            by_stem = {p.stem: p for p in paths if p.is_file()}
            if len(by_stem) != len(paths):
                raise ValueError(f'Duplicate stems/nonfiles: {split}/{key}')
            groups[split][key] = by_stem
        if len({frozenset(x) for x in groups[split].values()}) != 1:
            raise ValueError(f'Missing paired file: {split}')
        split_rows = (source/'Potsdam'/'splits'/f'{split}.txt').read_text().splitlines()
        listed = [Path(x.strip()).stem for x in split_rows if x.strip()]
        if len(listed) != len(set(listed)) or set(listed) != set(groups[split]['RGBIR']):
            raise ValueError(f'Split list differs from actual files: {split}')
    if {scene_id(s) for s in groups['val']['RGBIR']} != VAL_SCENES:
        raise ValueError('Validation scene set changed')
    if not set(groups['val']['RGBIR']).issubset(groups['all_train']['RGBIR']):
        raise ValueError('Expected validation subset of all_train')
    audit = {'repository': 'aamante/potsdam', 'revision': REVISION, 'files': {}, 'splits': {}}
    total_labels = np.zeros(7, dtype=np.int64)
    for split in groups:
        histogram = np.zeros(7, dtype=np.int64)
        for index, stem in enumerate(sorted(groups[split]['RGBIR'])):
            arrays = {}
            for key in MODALITIES:
                p = groups[split][key][stem]
                raw = p.read_bytes()
                relative = p.relative_to(source).as_posix()
                metadata_path = source/'.cache'/'huggingface'/'download'/(relative+'.metadata')
                metadata = metadata_path.read_text().splitlines()
                if metadata[0] != REVISION:
                    raise ValueError(f'Cached source revision mismatch: {relative}')
                digest = hashlib.sha256(raw).hexdigest()
                etag = metadata[1].strip('"')
                expected_hash = digest if len(etag) == 64 else hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()
                if expected_hash != etag:
                    raise ValueError(f'Download content checksum mismatch: {relative}')
                a, fmt = decode(raw)
                arrays[key] = a
                audit['files'][relative] = {'sha256': digest, 'bytes': len(raw), 'shape': list(a.shape), 'dtype': str(a.dtype), 'format': fmt, 'download_revision_verified': True, 'upstream_etag_verified': True}
            converted = convert_arrays(arrays['RGBIR'], arrays['dsm_last'], arrays['gt_no_boundary'])
            expected_shape = (6000, 6000) if split == 'test' else (512, 512)
            if converted[2].shape != expected_shape:
                raise ValueError(f'Unexpected sample dimensions: {split}/{stem}')
            histogram += np.bincount(arrays['gt_no_boundary'].ravel(), minlength=7)
            if index % 100 == 0 or split == 'test':
                print(f'audit {split}: {index+1}/{len(groups[split]["RGBIR"])}', flush=True)
        audit['splits'][split] = {'samples': len(groups[split]['RGBIR']), 'scenes': sorted({scene_id(s) for s in groups[split]['RGBIR']}), 'raw_label_histogram': histogram.tolist()}
        total_labels += histogram
    # Confirm that the duplicated validation sources really contain equal files.
    for stem in groups['val']['RGBIR']:
        for key in MODALITIES:
            a = groups['all_train'][key][stem].relative_to(source).as_posix()
            b = groups['val'][key][stem].relative_to(source).as_posix()
            if audit['files'][a]['sha256'] != audit['files'][b]['sha256']:
                raise ValueError(f'Validation copy content differs: {stem}/{key}')
    audit['status'] = 'PASS_ALL_DATA_FILES_DECODED_AND_UPSTREAM_CHECKSUM_VERIFIED'
    audit['raw_label_histogram_all_directories'] = total_labels.tolist()
    write_json(report_dir/'source_audit.json', audit)
    return groups, audit


def write_sample(root, split, stem, rgb, height, labels, fingerprints):
    paths = {'opt': root/split/'rgb'/f'{stem}.tif', 'sar': root/split/'ndsm'/f'{stem}.tif', 'label': root/split/'labels'/f'{stem}.png'}
    for key, image in [('opt', rgb), ('sar', height), ('label', labels)]:
        p = paths[key]
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists():
            raise FileExistsError(p)
        if key == 'label':
            Image.fromarray(image).save(p)
            reread = np.asarray(Image.open(p))
        else:
            tifffile.imwrite(p, image, photometric='rgb' if key=='opt' else 'minisblack', metadata=None)
            reread = tifffile.imread(p)
        if not np.array_equal(image, reread):
            raise ValueError(f'Converted data roundtrip mismatch: {p}')
        fingerprints[str(p)] = {'sha256': sha(p), 'bytes': p.stat().st_size}
    return {'id': stem, **{k: str(v) for k, v in paths.items()}, 'scene': scene_id(stem)}


def manifest(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['id', 'opt', 'sar', 'label', 'scene'])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('/root/datasets/Potsdam_aamante/source'))
    parser.add_argument('--prepared', type=Path, default=Path('/root/datasets/Potsdam_aamante/prepared_v1'))
    parser.add_argument('--upstream-index', type=Path, required=True)
    args = parser.parse_args()
    started = time.time()
    report_dir = ROOT/'reports'/'potsdam_preparation'
    report_dir.mkdir(parents=True, exist_ok=True)
    ready_path = report_dir/'READY.json'
    if args.prepared.exists() or ready_path.exists():
        raise FileExistsError('Prepared data or READY already exists; no overwrite permitted')
    groups, source_audit = audit_source(args.source, args.upstream_index, report_dir)
    args.prepared.mkdir(parents=True)
    rows = {s: [] for s in ('train', 'val', 'test')}
    scene_rows = []
    fingerprints = {}
    scene_fingerprints = {}
    opt_stat, height_stat = Moments(3), Moments(1)
    class_counts = {s: np.zeros(6, np.int64) for s in rows}
    ignored = {s: 0 for s in rows}
    empty_samples = {s: [] for s in rows}
    for source_split in ('all_train', 'test'):
        for index, stem in enumerate(sorted(groups[source_split]['RGBIR'])):
            if source_split == 'all_train':
                split = 'val' if scene_id(stem) in VAL_SCENES else 'train'
            else:
                split = 'test'
            arrays = [decode(groups[source_split][key][stem].read_bytes())[0] for key in MODALITIES]
            rgb, height, label = convert_arrays(*arrays)
            if split == 'test':
                scene_rows.append(write_sample(args.prepared, 'test_scenes', stem, rgb, height, label, scene_fingerprints))
                tiles = list(test_tiles(rgb, height, label))
            else:
                tiles = [(None, None, rgb, height, label)]
            for top, left, a, b, t in tiles:
                key = stem if top is None else f'{stem}_{left//512}_{top//512}'
                rows[split].append(write_sample(args.prepared, split, key, a, b, t, fingerprints))
                valid = t != 255
                if not valid.any():
                    empty_samples[split].append(key)
                class_counts[split] += np.bincount(t[valid], minlength=6)
                ignored[split] += int((~valid).sum())
            if split == 'train':
                # Exclude artificial right/bottom padding; include real boundary
                # pixels because the inputs are real even when labels are ignored.
                match = re.fullmatch(r'potsdam_\d+_\d+_(\d+)_(\d+)', stem)
                left, top = (int(x)*512 for x in match.groups())
                mask = np.zeros((512,512), bool)
                mask[:min(512,6000-top), :min(512,6000-left)] = True
                opt_stat.add(rgb, mask)
                height_stat.add(height, mask)
            if index % 100 == 0 or split == 'test':
                print(f'convert {source_split}: {index+1}/{len(groups[source_split]["RGBIR"])}', flush=True)
    if any(empty_samples.values()):
        raise ValueError(f'All-ignored samples need explicit handling: {empty_samples}')
    if {s: len(v) for s,v in rows.items()} != {'train':2736,'val':576,'test':2016}:
        raise ValueError('Unexpected prepared split counts')
    manifest_dir = ROOT/'manifests'/'potsdam_aamante'
    if manifest_dir.exists():
        raise FileExistsError(manifest_dir)
    for split in rows:
        manifest(manifest_dir/f'{split}.csv', rows[split])
    manifest(manifest_dir/'test_scenes.csv', scene_rows)
    write_json(report_dir/'data_fingerprints.json', {'files': fingerprints, 'scope':'Converted train/val/test files referenced by default benchmark manifests'})
    write_json(report_dir/'test_scene_fingerprints.json', {'files':scene_fingerprints})
    normalization = {'opt': opt_stat.result(), 'sar': height_stat.result()}
    stats = {'scope':'TRAIN_ONLY_ORIGINAL_EXTENT_EXCLUDING_SYNTHETIC_PADDING', 'normalization':normalization, 'pixel_count':opt_stat.count, 'class_names':['impervious_surface','building','low_vegetation','tree','car','clutter_background'], 'class_counts':{s:v.tolist() for s,v in class_counts.items()}, 'ignored_pixels':ignored}
    write_json(report_dir/'train_statistics.json', stats)
    fp = report_dir/'data_fingerprints.json'
    split_sha = {s: sha(manifest_dir/f'{s}.csv') for s in rows}
    dataset_fields = {'dataset':'POTSDAM_AAMANTE_RGB_NDSM', 'classes':6, 'opt_channels':3,'sar_channels':1,'strict_scene':True,'manifests':{s:str(manifest_dir/f'{s}.csv') for s in rows}, 'label_map':{**{i:i for i in range(6)},255:255},'normalization':normalization,'class_names':stats['class_names'],'protocol':PROTOCOL,'data_fingerprint_manifest':str(fp),'data_fingerprint_sha256':sha(fp),'split_sha256':split_sha,'dataset_repository':'aamante/potsdam','dataset_revision':REVISION,'auxiliary_modality':'LAStools_nDSM_8bit_decimeters_clipped25.5m_JPEG_product','metric_scope':'six_classes_all_nonignored_pixels','preparation_report':str(ready_path)}
    cfg = yaml.safe_load((ROOT/'configs'/'whu_main100.yaml').read_text())
    cfg.update(dataset_fields)
    cfg['tuning_status']='WHU_RECIPE_TRANSFER_POTSDAM_PILOT_NOT_RUN'
    cfg_path = ROOT/'configs'/'potsdam_aamante.yaml'
    if cfg_path.exists(): raise FileExistsError(cfg_path)
    cfg_path.write_text(yaml.safe_dump(cfg,sort_keys=False),encoding='utf8')
    # Dataset-specific copies of the CURRENT 17-method innovation benchmark.
    dest = ROOT/'configs'/'innovation'/'resnet18'/'potsdam'/'full'
    if dest.exists(): raise FileExistsError(dest)
    dest.mkdir(parents=True)
    innovation_configs = []
    from rsbench_innovation.model import validate_config
    for template in sorted((ROOT/'configs'/'innovation'/'resnet18'/'whu'/'full').glob('*.yaml')):
        item = yaml.safe_load(template.read_text())
        item.update(copy.deepcopy(dataset_fields))
        item['experiment_cohort']='POTSDAM_AAMANTE_INNOVATION_BATCH16_V1'
        item['recipe_status']='WHU_RECIPE_TRANSFER_POTSDAM_PILOT_NOT_RUN'
        validate_config(item)
        target = dest/template.name
        target.write_text(yaml.safe_dump(item,sort_keys=False),encoding='utf8')
        innovation_configs.append(str(target))
    from rsbench.data import audit_splits
    split_audit = audit_splits(dataset_fields['manifests'], True)
    ready = {'status':'CONVERTED_PENDING_INDEPENDENT_LOADER_VERIFICATION','repository':'aamante/potsdam','revision':REVISION,'source_data_files':len(source_audit['files']),'source_audit':str(report_dir/'source_audit.json'),'prepared':str(args.prepared),'split_counts':{s:len(v) for s,v in rows.items()},'test_original_scenes':len(scene_rows),'scene_split_audit':split_audit,'normalization_scope':stats['scope'],'label_map_source_to_prepared':{i:int(v) for i,v in enumerate(LABEL_LUT)},'rgb_selection_zero_based':[1,2,0],'all_converted_files_roundtrip':'PASS','innovation_configs':innovation_configs,'training_started':False,'elapsed_seconds':time.time()-started,'limitations':['Source scene disjointness does not prove geographical separation of adjacent scenes.','Eroded labels used in train/val/test; six-class benchmark differs from five-class paper protocols.','Efficiency is to be measured at explicit input size; no actual measurements or training performed.','Two datasets at equal epochs have different update counts; transferred WHU recipe is not tuned on Potsdam.']}
    write_json(ready_path,ready)
    print(json.dumps(ready,indent=2),flush=True)


if __name__ == '__main__':
    main()
