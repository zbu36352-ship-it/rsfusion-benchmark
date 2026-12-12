#!/usr/bin/env bash
# Innovation-only adapters: standard dual ResNet18 + exact common FPN64.
set -euo pipefail
cd /root/projects/rsfusion-benchmark
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export PYTHONUNBUFFERED=1
methods=(cmx_r18_fpn64 asanet_r18_fpn64 pad_r18_fpn64 cmfnet_r18_fpn64 ftransunet_r18_fpn64 esanet_se_r18_fpn64 sagate_r18_fpn64 multisenseseg_r18_fpn64 beyond_rgb_virtual_r18_fpn64 mobanet_r18_fpn64)
if [[ "${1:-}" == "--dry-run" ]]; then
    for method in "${methods[@]}"; do
        printf '%s: common FPN64, seed2026, 1epoch pilot -> verified receipt -> fresh100epoch training\n' "$method"
    done
    exit 0
fi
if [[ $# -gt 0 ]]; then
    printf 'Usage: bash tools/run_innovation_seed2026.sh [--dry-run]\n' >&2
    exit 2
fi
batch_dir="runs/innovation/seed2026_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$batch_dir"
printf 'New protocol batch directory: %s\n' "$PWD/$batch_dir"
for method in "${methods[@]}"; do
    source_cfg="configs/innovation/resnet18/pie/full/${method}_seed2026.yaml"
    method_dir="$batch_dir/$method"
    mkdir -p "$method_dir"
    .venv/bin/python - "$source_cfg" "$method_dir/pilot.yaml" <<'PY'
import sys,yaml
from pathlib import Path
cfg=yaml.safe_load(Path(sys.argv[1]).read_text())
assert cfg['seed']==2026 and cfg['head']=='fpn64'
cfg['pilot_epochs']=1
Path(sys.argv[2]).write_text(yaml.safe_dump(cfg,sort_keys=False))
PY
    .venv/bin/python -u tools/innovation_benchmark.py --train --pilot \
        --config "$method_dir/pilot.yaml" --device cuda --run-dir "$method_dir/pilot" \
        2>&1 | tee "$method_dir/pilot.log"
    .venv/bin/python - "$source_cfg" "$method_dir/pilot/receipt.json" "$method_dir/full.yaml" <<'PY'
import sys,yaml,hashlib
from pathlib import Path
cfg=yaml.safe_load(Path(sys.argv[1]).read_text())
path=Path(sys.argv[2])
cfg['recipe_status']='LOCKED'
cfg['pilot_receipt']={'path':str(path.resolve()),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
Path(sys.argv[3]).write_text(yaml.safe_dump(cfg,sort_keys=False))
PY
    # The runtime validates pilot hash/config/source/data/method/seed and successful updates.
    .venv/bin/python -u tools/innovation_benchmark.py --train \
        --config "$method_dir/full.yaml" --device cuda --run-dir "$method_dir/full" \
        2>&1 | tee "$method_dir/full.log"
done
printf 'Ten innovation-only runs completed: %s\n' "$PWD/$batch_dir"

