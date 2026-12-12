#!/usr/bin/env bash
# WHU seed100: reuse completed FTransUNet pilot; train remaining five methods serially.
set -Eeuo pipefail

cd /root/projects/rsfusion-benchmark
PYTHON="$PWD/.venv/bin/python"
CONFIG_ROOT="$PWD/configs/innovation/resnet18/whu/full"
METHODS=(
  ftransunet_r18_fpn64
  multisenseseg_r18_fpn64
  refnet_r18_fpn64
  mcanet_r18_fpn64
  whfnet_r18_fpn64
)

if [[ $# -gt 1 || ( $# -eq 1 && "$1" != --plan ) ]]; then
  printf 'Usage: bash %s [--plan]\n' "$0" >&2
  exit 2
fi

# Always check the exact cohort without starting a model or writing outputs.
"$PYTHON" - "$CONFIG_ROOT" "${METHODS[@]}" <<'PY'
import sys,yaml
from pathlib import Path
from rsbench_innovation.model import METHODS,BASELINES,validate_config
root=Path(sys.argv[1]);selected=sys.argv[2:]
from rsbench_innovation.protocol import comparison_signature
expected={'ftransunet_r18_fpn64','multisenseseg_r18_fpn64','refnet_r18_fpn64','mcanet_r18_fpn64','whfnet_r18_fpn64'}
assert len(selected)==len(set(selected))==5 and set(selected)==expected
reference=yaml.safe_load((root/'concat_r18_fpn64_seed100.yaml').read_text())
reference_signature=comparison_signature(reference)
for i,method in enumerate(selected,1):
    cfg=yaml.safe_load((root/f'{method}_seed100.yaml').read_text())
    validate_config(cfg)
    assert comparison_signature(cfg)==reference_signature, 'Common benchmark conditions differ from concat'
    assert cfg['method']==method and cfg['seed']==cfg['init_seed']==100
    assert cfg['experiment_cohort']=='WHU_INNOVATION_BATCH16_V1'
    assert cfg['microbatch']==16 and cfg['accumulation_steps']==1
    assert cfg['epochs']==100 and cfg['recipe_status']=='PILOT_REQUIRED'
    print(f'{i:02d}/5 {method}: WHU, seed100, actual batch16, pilot1 (reuse for FTransUNet) + full100',flush=True)
PY

if [[ ${1:-} == --plan ]]; then
  exit 0
fi

unset CUDA_LAUNCH_BLOCKING
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
"$PYTHON" -c 'import torch; assert torch.cuda.is_available(), "CUDA is required"; print(torch.cuda.get_device_name(0),flush=True)'

RUN_ROOT="$PWD/runs/innovation_whu_remaining5_reuse_pilot_seed100_b16_serial_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -- "$RUN_ROOT"
mkdir -- "$RUN_ROOT/logs" "$RUN_ROOT/pilot" "$RUN_ROOT/full" "$RUN_ROOT/locked_configs"
cp -- "${BASH_SOURCE[0]}" "$RUN_ROOT/launcher.sh"
CURRENT_METHOD=preflight
trap 'printf "\nStopped at %s. Outputs and logs: %s\n" "$CURRENT_METHOD" "$RUN_ROOT" >&2' ERR
printf '\nOutputs: %s\n' "$RUN_ROOT"

for CURRENT_METHOD in "${METHODS[@]}"; do
  CONFIG="$CONFIG_ROOT/${CURRENT_METHOD}_seed100.yaml"
  PILOT_DIR="$RUN_ROOT/pilot/$CURRENT_METHOD"
  FULL_DIR="$RUN_ROOT/full/$CURRENT_METHOD"
  LOCKED_CONFIG="$RUN_ROOT/locked_configs/${CURRENT_METHOD}_seed100.yaml"

  if [[ "$CURRENT_METHOD" == ftransunet_r18_fpn64 ]]; then
    PILOT_DIR="$PWD/runs/debug_ftransunet_20261025_191434/pilot"
    test -s "$PILOT_DIR/receipt.json"
    printf '\n[%s] reusing completed pilot: %s\n' "$CURRENT_METHOD" "$PILOT_DIR"
  else
  printf '\n[%s] pilot, 1 epoch\n' "$CURRENT_METHOD"
  "$PYTHON" tools/innovation_benchmark.py \
    --train --pilot --device cuda \
    --config "$CONFIG" --run-dir "$PILOT_DIR" \
    2>&1 | tee "$RUN_ROOT/logs/${CURRENT_METHOD}_pilot.log"

  fi

  # Validate completed pilot; save a new locked recipe without changing source YAML.
  "$PYTHON" - "$CONFIG" "$PILOT_DIR/receipt.json" "$LOCKED_CONFIG" <<'PY'
import sys,hashlib,yaml
from pathlib import Path
from rsbench_innovation.runtime import validate_pilot_receipt
cfg_path,receipt_path,output=map(Path,sys.argv[1:])
cfg=yaml.safe_load(cfg_path.read_text())
cfg['recipe_status']='LOCKED'
cfg['pilot_receipt']={'path':str(receipt_path.resolve()),'sha256':hashlib.sha256(receipt_path.read_bytes()).hexdigest()}
validate_pilot_receipt(cfg)
with output.open('x') as stream:yaml.safe_dump(cfg,stream,sort_keys=False)
print('Validated pilot and saved locked recipe:',output,flush=True)
PY

  printf '\n[%s] formal training, 100 epochs\n' "$CURRENT_METHOD"
  "$PYTHON" tools/innovation_benchmark.py \
    --train --device cuda \
    --config "$LOCKED_CONFIG" --run-dir "$FULL_DIR" \
    2>&1 | tee "$RUN_ROOT/logs/${CURRENT_METHOD}_full.log"
done

printf '\nAll 5 remaining-method runs completed. Outputs: %s\n' "$RUN_ROOT"
