#!/usr/bin/env bash
# seed100 only; ten innovation methods, optional matched Concat baseline.
set -euo pipefail
cd /root/projects/rsfusion-benchmark
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export PYTHONUNBUFFERED=1
selection=ten
dry=0
for arg in "$@"; do
    case "$arg" in
        --dry-run) dry=1 ;;
        --with-concat)
            [[ "$selection" == ten ]] || { printf 'Use only one selection flag\n' >&2; exit 2; }
            selection=eleven ;;
        --concat-only)
            [[ "$selection" == ten ]] || { printf 'Use only one selection flag\n' >&2; exit 2; }
            selection=concat ;;
        *) printf 'Usage: bash tools/run_innovation_seed100.sh [--with-concat | --concat-only] [--dry-run]\n' >&2; exit 2 ;;
    esac
done
methods=(cmx_r18_fpn64 asanet_r18_fpn64 pad_r18_fpn64 cmfnet_r18_fpn64 ftransunet_r18_fpn64 esanet_se_r18_fpn64 sagate_r18_fpn64 multisenseseg_r18_fpn64 beyond_rgb_virtual_r18_fpn64 mobanet_r18_fpn64)
if [[ "$selection" == eleven ]]; then
    methods=(concat_r18_fpn64 "${methods[@]}")
elif [[ "$selection" == concat ]]; then
    methods=(concat_r18_fpn64)
fi
# Validate the executed configs before any training or output-directory mutation.
.venv/bin/python - "${methods[@]}" <<'PY'
import sys,yaml
from pathlib import Path
from rsbench_innovation.model import validate_config
from rsbench_innovation.protocol import comparison_signature
cfgs=[]
for method in sys.argv[1:]:
    path=Path(f'configs/innovation/resnet18/pie/full/{method}_seed100.yaml')
    cfg=yaml.safe_load(path.read_text());validate_config(cfg)
    assert cfg['seed']==100 and cfg['init_seed']==100 and cfg['epochs']==100
    cfgs.append(cfg)
ignored={'method','mechanism','adaptation_status','fusion_objective_variant'}
common=lambda c:{k:v for k,v in c.items() if k not in ignored}
assert all(common(c)==common(cfgs[0]) for c in cfgs),'Common recipe differs'
assert len({comparison_signature(c) for c in cfgs})==1
for cfg in cfgs:
    print(cfg['method']+': seed=100, init_seed=100, 1epoch pilot + fresh100epochs, common FPN64',flush=True)
print('Common recipe verified; PAD amplitude/MoBa MCRM are retained method-specific objectives.',flush=True)
PY
if [[ "$dry" == 1 ]]; then exit 0; fi
batch_dir="runs/innovation/seed100_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$batch_dir"
printf 'Batch directory: %s\n' "$PWD/$batch_dir"
for method in "${methods[@]}"; do
    source_cfg="configs/innovation/resnet18/pie/full/${method}_seed100.yaml"
    method_dir="$batch_dir/$method"
    mkdir -p "$method_dir"
    .venv/bin/python - "$source_cfg" "$method_dir/pilot.yaml" <<'PY'
import sys,yaml
from pathlib import Path
cfg=yaml.safe_load(Path(sys.argv[1]).read_text())
cfg['pilot_epochs']=1
Path(sys.argv[2]).write_text(yaml.safe_dump(cfg,sort_keys=False))
PY
    printf '\nStarting %s pilot\n' "$method"
    .venv/bin/python -u tools/innovation_benchmark.py --train --pilot \
        --config "$method_dir/pilot.yaml" --device cuda --run-dir "$method_dir/pilot" \
        2>&1 | tee "$method_dir/pilot.log"
    .venv/bin/python - "$source_cfg" "$method_dir/pilot/receipt.json" "$method_dir/full.yaml" <<'PY'
import sys,yaml,hashlib
from pathlib import Path
cfg=yaml.safe_load(Path(sys.argv[1]).read_text());path=Path(sys.argv[2])
cfg['recipe_status']='LOCKED'
cfg['pilot_receipt']={'path':str(path.resolve()),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
Path(sys.argv[3]).write_text(yaml.safe_dump(cfg,sort_keys=False))
PY
    printf '\nStarting %s seed100 fresh100epochs\n' "$method"
    .venv/bin/python -u tools/innovation_benchmark.py --train \
        --config "$method_dir/full.yaml" --device cuda --run-dir "$method_dir/full" \
        2>&1 | tee "$method_dir/full.log"
done
printf '\nCompleted all selected runs. Results: %s\n' "$PWD/$batch_dir"

