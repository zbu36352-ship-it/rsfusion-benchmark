"""Generate the separate R18 decision track; --execute explicitly starts jobs."""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rsbench_decision.provenance import source_lock, file_sha
from rsbench_decision.engine import validate_cfg, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=['pie', 'whu'], default=['pie', 'whu'])
    parser.add_argument('--methods', nargs='+', choices=['efn', 'df_fcn'], default=['efn', 'df_fcn'])
    parser.add_argument('--seeds', nargs='+', type=int, choices=[2026, 2027, 2028], default=[2026, 2027, 2028])
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    args = parser.parse_args()
    jobs = []
    for dataset in dict.fromkeys(args.datasets):
        source = ROOT / ('configs/pie_concat_100_resume.yaml' if dataset == 'pie' else 'configs/whu_main100.yaml')
        base = yaml.safe_load(source.read_text())
        for method in dict.fromkeys(args.methods):
            for seed in dict.fromkeys(args.seeds):
                cfg = copy.deepcopy(base)
                cfg.update(method=method, backbone='resnet18', track='PURE_DECISION_RESNET18_FPN64_ADAPTED_V1',
                           seed=seed, init_seed=seed, fusion_stages=[], feedback=False,
                           persistent_workers=False, resumable=True)
                cfg['decision'] = (dict(evidence_floor=1e-4, fused_loss='corrected_author_index') if method == 'efn'
                                   else dict(prior_mode='train_labels_only', prior_smoothing=1.0,
                                             conditional_policy='identity_common_class_aligned', EM_implemented=False))
                validate_cfg(cfg)
                target = ROOT / 'configs/decision_resnet18' / dataset / f'{method}_seed{seed}.yaml'
                target.parent.mkdir(parents=True, exist_ok=True)
                content = yaml.safe_dump(cfg, sort_keys=False)
                if target.exists() and target.read_text() != content:
                    raise FileExistsError('Existing generated config differs; preserve and inspect: ' + str(target))
                if not target.exists():
                    target.write_text(content)
                output = ROOT / 'runs' / f'{dataset}_decision_resnet18_v1' / f'{method}_seed{seed}'
                command = [str(ROOT / '.venv/bin/python'), '-u', str(ROOT / 'tools/decision_benchmark.py'),
                           '--train', '--device', args.device, '--config', str(target), '--output', str(output)]
                jobs.append(dict(dataset=dataset, method=method, seed=seed, config=str(target),
                                 config_sha256=file_sha(target), output=str(output), command=command,
                                 base_config=str(source), base_config_sha256=file_sha(source)))
    report = ROOT / 'reports/decision_setup'
    report.mkdir(parents=True, exist_ok=True)
    plan = dict(track='PURE_DECISION_RESNET18_FPN64_ADAPTED_V1', source_lock=source_lock(), jobs=jobs,
                expected_epochs=100, training_started=args.execute,
                scope='EFN corrected dense adapter / DF-FCN aligned same-class posterior adapter; not full native papers')
    write_json(report / 'plan.json', plan)
    print(json.dumps(dict(jobs=len(jobs), datasets=args.datasets, methods=args.methods,
                         seeds=args.seeds, training_started=args.execute), indent=2))
    if args.execute:
        for job in jobs:
            if source_lock() != plan['source_lock'] or file_sha(job['config']) != job['config_sha256']:
                raise ValueError('Plan source or config changed')
            subprocess.run(job['command'], cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
