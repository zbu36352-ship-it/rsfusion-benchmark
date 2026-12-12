#!/usr/bin/env bash
# Ten explicitly selected methods, one GPU job at a time. No automatic retries.
set -uo pipefail
trap 'echo "Queue interrupted; use an explicit checkpoint resume for unfinished jobs."; exit 130' INT TERM
cd /root/projects/rsfusion-benchmark || exit 1
DATASET="${1:-pie}"
MODE="${2:-run}"
RUN_ROOT="${3:-runs/mechanism_selected10_swin_t_$(date +%Y%m%d_%H%M%S)}"
case "$DATASET" in
  pie) DATASETS=(pie) ;;
  whu) DATASETS=(whu) ;;
  both) DATASETS=(pie whu) ;;
  *) echo "Usage: bash $0 [pie|whu|both] [run|--dry-run] [run_root]"; exit 2 ;;
esac
case "$MODE" in run|--dry-run) ;; *) echo "Unknown mode: $MODE"; exit 2 ;; esac
METHODS=(cmx asanet sa_gate pad_reg cmf_ms4 phf_amf_iconvgru rgb sar mean concat)
PYTHON=.venv/bin/python
if [[ ! -x "$PYTHON" ]]; then echo "Missing project Python: $PYTHON"; exit 2; fi
# Read and verify the prepared selection; this never rewrites a running config.
"$PYTHON" - <<'PY'
from pathlib import Path
import json,hashlib
from rsbench_mechanism.runtime import _prepare_training
import yaml
plan=json.loads(Path('reports/mechanism_selected10/plan.json').read_text())
assert len(plan['jobs'])==60
for job in plan['jobs']:
 p=Path(job['config'])
 if hashlib.sha256(p.read_bytes()).hexdigest()!=job['sha256']:raise RuntimeError('Selected config changed: '+str(p))
 _prepare_training(yaml.safe_load(p.read_text()),False)
print('Verified selected10: Swin-T,100epochs,microbatch2xaccum8,seeds2026/2027/2028; PAD-reg; no Mamba.')
PY
if [[ $? -ne 0 ]]; then exit 2; fi
if [[ "$MODE" == run ]]; then
  mkdir -p "$RUN_ROOT/logs" || exit 2
  exec 9>runs/.mechanism_selected10_gpu.lock
  if ! flock -n 9; then echo "Another selected10 queue holds the GPU lock."; exit 3; fi
  printf 'dataset\tmethod\tseed\tstatus\tlog\n' >> "$RUN_ROOT/queue_status.tsv"
  echo "RUN_ROOT=$RUN_ROOT"
fi
failed=0
for dataset in "${DATASETS[@]}"; do
  for method in "${METHODS[@]}"; do
    for seed in 2026 2027 2028; do
      config="configs/mechanism_selected10/swin_t/$dataset/${method}_seed${seed}.yaml"
      output="$RUN_ROOT/$dataset/${method}_seed${seed}"
      log="$RUN_ROOT/logs/${dataset}_${method}_seed${seed}.log"
      cmd=("$PYTHON" -u tools/mechanism_benchmark.py --train --device cuda --config "$config" --run-dir "$output")
      if [[ "$MODE" == --dry-run ]]; then printf '%q ' "${cmd[@]}"; printf '\n'; continue; fi
      if [[ -e "$output" ]]; then
        echo "SKIP existing run directory (no automatic retry): $output"
        printf '%s\t%s\t%s\tSKIP_EXISTING\t%s\n' "$dataset" "$method" "$seed" "$log" >> "$RUN_ROOT/queue_status.tsv"
        continue
      fi
      echo "START $dataset $method seed=$seed $(date -Is)"
      if "${cmd[@]}" 2>&1 | tee "$log"; then
        printf '%s\t%s\t%s\tCOMPLETED\t%s\n' "$dataset" "$method" "$seed" "$log" >> "$RUN_ROOT/queue_status.tsv"
      else
        failed=$((failed+1))
        printf '%s\t%s\t%s\tFAILED\t%s\n' "$dataset" "$method" "$seed" "$log" >> "$RUN_ROOT/queue_status.tsv"
        echo "FAILED: $dataset $method seed=$seed; retained log; continuing next job."
      fi
    done
  done
done
if [[ "$MODE" == run ]]; then echo "Queue finished. Failed=$failed; status=$RUN_ROOT/queue_status.tsv"; fi
[[ "$failed" -eq 0 ]]
