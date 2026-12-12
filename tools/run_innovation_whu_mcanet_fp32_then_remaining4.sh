#!/usr/bin/env bash
set -Eeuo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
unset CUDA_LAUNCH_BLOCKING
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1
RECOVERY="$PWD/runs/innovation_whu_selected7_seed100_b16_serial_20261025_224654_3460005/mcanet_fp32_recovery_v1"
if [[ ! -s "$RECOVERY/full/receipt.json" ]]; then
  .venv/bin/python -u tools/mcanet_fp32_recovery.py run 2>&1 | tee -a "$RECOVERY/continuation.log"
fi
.venv/bin/python - "$RECOVERY/full/receipt.json" <<'PY'
import json,sys
r=json.load(open(sys.argv[1]))
assert r['status']=='COMPLETED' and r['epochs_completed']==100
assert r['numerical_recovery']['policy']=='MCAM_ATTENTION_FP32_V1'
PY
bash tools/run_innovation_whu_after_mcanet_remaining4.sh
