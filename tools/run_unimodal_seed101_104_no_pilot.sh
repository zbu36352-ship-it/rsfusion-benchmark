#!/usr/bin/env bash
set -euo pipefail
cd /root/projects/rsfusion-benchmark
for seed in 101 102 103 104; do
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python -u tools/unimodal_multiseed_benchmark.py \
    --train --experiment all --seed "$seed" --device cuda \
    --skip-pilot --resume \
    --run-root "runs/unimodal_seed${seed}_b16_no_pilot"
done
