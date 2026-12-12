"""Inspect channels/labels/ranges and compute train-only normalization; no silent config changes."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from rsbench.data import read_manifest, read_image, write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', required=True, help='TRAIN only')
    p.add_argument('--opt-scale', type=float, required=True)
    p.add_argument('--sar-scale', type=float, required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    scales = {'opt': args.opt_scale, 'sar': args.sar_scale}
    if min(scales.values()) <= 0:
        raise ValueError('Scales must be positive')
    totals = {}
    labels = set()
    for row in read_manifest(args.manifest):
        labels.update(np.unique(read_image(row['label'])).tolist())
        for key in ('opt', 'sar'):
            raw = read_image(row[key]).astype(np.float64)
            if not np.isfinite(raw).all():
                raise ValueError(f'Nonfinite pixels in {row[key]}')
            flat = raw.reshape(-1, raw.shape[-1])
            x = flat / scales[key]
            if key not in totals:
                totals[key] = {'sum': np.zeros(x.shape[-1]), 'sqsum': np.zeros(x.shape[-1]), 'count': 0, 'min': float(raw.min()), 'max': float(raw.max())}
            stat = totals[key]
            stat['sum'] += x.sum(0)
            stat['sqsum'] += (x * x).sum(0)
            stat['count'] += len(x)
            stat['min'] = min(stat['min'], float(raw.min()))
            stat['max'] = max(stat['max'], float(raw.max()))
    result = {'scope': 'TRAIN_ONLY', 'raw_label_values': sorted(labels), 'normalization': {}}
    for key, stat in totals.items():
        mean = stat['sum'] / stat['count']
        std = np.sqrt(np.maximum(stat['sqsum'] / stat['count'] - mean**2, 0))
        if (std <= 0).any():
            raise ValueError(f'Constant channel: {key}; review before normalization')
        result['normalization'][key] = {'scale': scales[key], 'mean': mean.tolist(), 'std': std.tolist()}
        result[key + '_raw_range'] = [stat['min'], stat['max']]
    write_json(args.output, result)
    print(result)


if __name__ == '__main__':
    main()
