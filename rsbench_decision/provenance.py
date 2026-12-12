import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_sources():
    manifest = json.loads((ROOT / 'third_party_decision/source_manifest.json').read_text())
    for record in manifest['sources']:
        for relative, expected in record['files_sha256'].items():
            if file_sha(ROOT / 'third_party_decision' / relative) != expected:
                raise ValueError('Author source changed: ' + relative)
    return manifest


def source_lock():
    verify_sources()
    paths = [*sorted((ROOT / 'rsbench_decision').glob('*.py')),
             *sorted((ROOT / 'third_party_decision').rglob('*.py')),
             ROOT / 'third_party_decision/source_manifest.json',
             ROOT / 'tools/decision_benchmark.py', ROOT / 'tools/prepare_decision_benchmark.py',
             ROOT / 'run.py', ROOT / 'measure_efficiency.py', ROOT / 'flops_report.py',
             ROOT / 'rsbench/model.py', ROOT / 'rsbench/data.py', ROOT / 'rsbench/metrics.py']
    for record in verify_sources()['sources']:
        paths += [ROOT / 'third_party_decision' / name for name in record['files_sha256'] if 'LICENSE' in name]
    return {p.relative_to(ROOT).as_posix(): file_sha(p) for p in sorted(set(paths))}
