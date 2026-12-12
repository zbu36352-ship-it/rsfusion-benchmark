"""CPU-only real training-sample wiring check, never produces accuracy results."""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
import yaml
from rsbench.data import PairedDataset, audit_splits
from rsbench_decision.model import DecisionBenchmarkModel
from rsbench_decision.provenance import source_lock
from rsbench_decision.engine import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=['pie', 'whu'], default=['pie', 'whu'])
    args = parser.parse_args()
    torch.set_num_threads(2)
    rows = []
    for dataset in args.datasets:
        for method in ['efn', 'df_fcn']:
            config_path = ROOT / f'configs/decision_resnet18/{dataset}/{method}_seed2026.yaml'
            cfg = yaml.safe_load(config_path.read_text())
            split_audit = audit_splits(cfg['manifests'], True)
            cfg['pretrained'] = False
            samples = PairedDataset(cfg['manifests']['train'], cfg, train=True)
            selected = [samples[0], samples[1]]
            opt = torch.stack([item[0] for item in selected])
            sar = torch.stack([item[1] for item in selected])
            target = torch.stack([item[2] for item in selected])
            model = DecisionBenchmarkModel(cfg).train()
            if method == 'df_fcn':
                model.fusion.set_prior([1.] * cfg['classes'])
            output = model(opt, sar)
            loss, parts = model.training_loss(target)
            loss.backward()
            bad = [name for name, p in model.named_parameters()
                   if p.grad is None or not torch.isfinite(p.grad).all()]
            if bad or not torch.isfinite(loss) or not torch.isfinite(output).all():
                raise RuntimeError('Real-sample wiring failure: ' + ','.join(bad))
            rows.append(dict(dataset=dataset, method=method, shape=list(output.shape),
                             train_sample_ids=[item[3] for item in selected], loss=float(loss.detach()),
                             loss_parts={key: float(value.detach()) for key, value in parts.items()},
                             gradients_all_finite=True, split_audit=split_audit,
                             prior='TEST_ONLY_UNIFORM_NOT_PRODUCTION' if method == 'df_fcn' else 'NOT_REQUIRED'))
    path = ROOT / 'reports/decision_setup/real_data_readiness.json'
    write_json(path, dict(status='PASS', device='CPU_ONLY', pretrained=False,
                         purpose='TRAINING_SAMPLE_WIRING_ONLY_NOT_ACCURACY_OR_EFFICIENCY',
                         source_lock=source_lock(), cases=rows))
    print(json.dumps(dict(status='PASS', real_data_cases=len(rows), device='cpu')))


if __name__ == '__main__':
    main()
