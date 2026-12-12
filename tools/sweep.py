"""Sequential runs on a single 8GB GPU. Stops on the first failure."""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flops_report import summary_flops


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--methods', nargs='+', default=['rgb', 'sar', 'early_concat', 'add', 'concat', 'aff', 'iaff', 'cmx', 'asanet', 'pad', 'late_logits'])
    p.add_argument('--seeds', nargs='+', type=int, default=[2026, 2027, 2028])
    p.add_argument('--synthetic', action='store_true')
    p.add_argument('--precision', choices=['fp32','amp','both'], default='both',help='Inference efficiency modes measured after each training run')
    args = p.parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    results = []
    for method in args.methods:
        for seed in args.seeds:
            folder = root / f'{method}_seed{seed}'
            command = [sys.executable, 'run.py', '--config', args.config, '--method', method, '--seed', str(seed), '--output', str(folder)]
            if args.synthetic:
                command.append('--synthetic')
            subprocess.run(command, check=True)
            scores = json.loads((folder / 'test_metrics.json').read_text())
            config = json.loads((folder / 'config.json').read_text())
            track = 'strategy_baseline' if method in {'rgb', 'sar', 'early_concat', 'late_logits'} else 'interactive_features' if config.get('feedback') else 'terminal_features'
            for precision in (['fp32','amp'] if args.precision=='both' else [args.precision]):
                efficiency_path=folder/f'efficiency_{precision}.json'
                command=[sys.executable,'measure_efficiency.py','--config',args.config,'--checkpoint',str(folder/'best.pt'),
                         '--output',str(efficiency_path),'--size',str(config.get('train_crop',256)),'--batch','1']
                if precision=='amp':command.append('--amp')
                subprocess.run(command,check=True)
                efficiency=json.loads(efficiency_path.read_text())
                results.append({'method': method, 'track': track, 'fusion_stages': str(config.get('fusion_stages')),
                                'seed': seed, 'mIoU': scores['mIoU'], 'mF1': scores['mF1'], 'OA': scores['OA'],
                                'synthetic_only': scores['synthetic_only'],'precision':precision,
                                'accuracy_precision':'AMP_FP16' if config.get('amp') else 'FP32',
                                **summary_flops(efficiency),
                                'total_parameters':efficiency['total_parameters'],
                                'fusion_parameters':sum(v['parameters'] for v in efficiency['fusion_stages'].values()),
                                'model_median_ms':efficiency['model']['median_ms'],'model_p95_ms':efficiency['model']['p95_ms'],
                                'images_per_second':efficiency['model']['images_per_second'],
                                'incremental_peak_MiB':efficiency['model']['incremental_peak_MiB'],
                                'checkpoint_sha256':efficiency['checkpoint_sha256']})
            with (root / 'summary.csv').open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(results[0]))
                writer.writeheader()
                writer.writerows(results)


if __name__ == '__main__':
    main()
