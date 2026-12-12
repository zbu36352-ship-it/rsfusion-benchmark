#!/usr/bin/env bash
# Run four faithful transfers serially. Pilot is separate from the100epoch run.
set -euo pipefail
cd /root/projects/rsfusion-benchmark
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export PYTHONUNBUFFERED=1
methods=(cmf_full_r18 ftrans_full_r18 phf_full_r18 mft_patch_r18)
if [[ "${1:-}" == "--dry-run" ]]; then
    for method in "${methods[@]}"; do
        printf '%s: seed2026, 1epoch pilot -> validate receipt -> fresh100epoch training\n' "$method"
    done
    exit 0
fi
if [[ $# -gt 0 ]]; then
    printf 'Usage: bash tools/run_faithful_seed2026.sh [--dry-run]\n' >&2
    exit 2
fi
batch_dir="runs/faithful/seed2026_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$batch_dir"
printf 'Batch directory: %s\n' "$PWD/$batch_dir"
for method in "${methods[@]}"; do
    source_cfg="configs/faithful/resnet18/pie/full/${method}_seed2026.yaml"
    method_dir="$batch_dir/$method"
    mkdir -p "$method_dir"
    # Copies snapshot the selected recipe; original configs are never rewritten.
    .venv/bin/python - "$source_cfg" "$method_dir/pilot.yaml" <<'PY'
import sys,yaml
from pathlib import Path
cfg=yaml.safe_load(Path(sys.argv[1]).read_text())
assert cfg['seed']==2026 and cfg['epochs']==100
cfg['pilot_epochs']=1
Path(sys.argv[2]).write_text(yaml.safe_dump(cfg,sort_keys=False))
PY
    printf '\nStarting %s pilot\n' "$method"
    .venv/bin/python -u tools/faithful_benchmark.py --train --pilot \
        --config "$method_dir/pilot.yaml" --device cuda --run-dir "$method_dir/pilot" \
        2>&1 | tee "$method_dir/pilot.log"
    .venv/bin/python - "$source_cfg" "$method_dir/pilot/receipt.json" "$method_dir/full.yaml" <<'PY'
import sys,yaml,json,math,hashlib
from pathlib import Path
cfg=yaml.safe_load(Path(sys.argv[1]).read_text())
path=Path(sys.argv[2]);receipt=json.loads(path.read_text())
assert receipt['status']=='COMPLETED' and receipt['scope']=='PILOT_NOT_BENCHMARK'
assert receipt['epochs_completed']==1 and receipt['seeds']==[2026]
assert receipt['identity']['method']==cfg['method']
for row in receipt['history']:
    stats=row['train']
    assert stats['optimizer_steps']>0, 'Pilot performed no successful optimizer updates'
    assert stats['amp_skipped_updates']==0, 'Pilot skipped AMP updates; inspect before full training'
    assert math.isfinite(stats['CE']) and math.isfinite(row['val']['mIoU'])
cfg['recipe_status']='LOCKED'
cfg['pilot_receipt']={'path':str(path.resolve()),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                      'decision':'unchanged recipe after completed oneepoch pilot; not hyperparameter optimization'}
Path(sys.argv[3]).write_text(yaml.safe_dump(cfg,sort_keys=False))
PY
    printf '\nStarting %s seed2026 full100epochs from initial weights\n' "$method"
    .venv/bin/python -u tools/faithful_benchmark.py --train \
        --config "$method_dir/full.yaml" --device cuda --run-dir "$method_dir/full" \
        2>&1 | tee "$method_dir/full.log"
done
printf '\nAll four experiments completed. Results: %s\n' "$PWD/$batch_dir"
