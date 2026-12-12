"""Export existing efficiency measurements without inference or training."""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flops_report import summary_flops


def collect(root):
    rows = []
    for path in sorted(root.rglob('efficiency_*.json')):
        d = json.loads(path.read_text())
        cfg = d['config']
        if cfg.get('dataset') == 'SYNTHETIC_ONLY':
            continue
        score_path = path.parent / 'test_metrics.json'
        if not score_path.exists():
            continue
        scores = json.loads(score_path.read_text())
        if scores.get('synthetic_only', False):
            continue
        reference = d
        reference_path = path
        if d.get('amp', False) and d.get('FLOPs_precision') != 'FP32_REFERENCE':
            fp32 = path.with_name('efficiency_fp32.json')
            if fp32.exists():
                candidate = json.loads(fp32.read_text())
                if (not candidate.get('amp', False) and candidate.get('checkpoint_sha256')
                        and all(candidate[k] == d[k] for k in ('checkpoint_sha256', 'batch', 'input_hw', 'config_sha256'))):
                    reference, reference_path = candidate, fp32
        rows.append({
            'run_directory': str(path.parent.resolve()),
            'method': d['method'], 'seed': cfg['seed'], 'epochs': cfg['epochs'],
            'dataset': cfg['dataset'], 'precision': d['precision'],
            'batch': d['batch'], 'input_height': d['input_hw'][0], 'input_width': d['input_hw'][1],
            'mIoU': scores['mIoU'],
            'accuracy_precision': 'AMP_FP16' if cfg.get('amp') else 'FP32',
            'total_parameters': d['total_parameters'],
            **summary_flops(reference),
            'FLOPs_measurement_source': str(reference_path.resolve()),
            'checkpoint_sha256': d['checkpoint_sha256'],
            'measurement_source': str(path.resolve()),
        })
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    rows = collect(args.root)
    if not rows:
        p.error('No completed real-data efficiency measurements found')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + '.tmp')
    with temporary.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, args.output)
    print(json.dumps({'rows': len(rows), 'output': str(args.output), 'training_or_inference_performed': False}))


if __name__ == '__main__':
    main()
