#!/usr/bin/env bash
set -Eeuo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
unset CUDA_LAUNCH_BLOCKING
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
.venv/bin/python -u tools/finalize_mfnet_flops.py
bash tools/run_innovation_whu_after_mfnet_remaining2.sh
