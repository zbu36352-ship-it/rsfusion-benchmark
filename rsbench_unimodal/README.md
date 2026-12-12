# WHU and Potsdam single-modality experiments

Five runs: WHU RGB / SAR, Potsdam RGB / nDSM / NIR. Potsdam RGB is shared by
RGB+nDSM and RGB+NIR: all 2736/576/2016 ordered train/val/test rows reference
identical RGB and label paths, scene IDs, class mapping and RGB normalization.
The plan rechecks this equivalence every time it is invoked.

The old `rsbench_mechanism_v2` RGB/SAR runs use other seeds and a different
common-head initialization. These new baselines match the currently running
innovation recipe: seed/init_seed100, actual local B16, accumulation1,
100 formal epochs, AdamW lr1e-4 wd0.01, poly0.9 per successful update,
clip1, crop256, random flips, AMP init_scale1024, workers2, drop_last,
eval B1 with nonoverlapping256 tiles. Dataset-specific normalization,
label maps, pinned splits and pretrained ResNet18 weights are retained.
Only one encoder is constructed, with the same source class and checkpoint
as the existing dual-encoder runs. The exact common FPNHead(width64) is
initialized with seed+2. The 1-channel stem sums pretrained RGB weights.
The objective is dense CE over valid pixels. No fusion losses apply.

The data loader reads only the selected input and label, preserving the
existing per-sample/per-epoch augmentation RNG. An unused zero tensor only
maintains the existing `(opt, auxiliary, label, id)` runtime interface.
It never enters the single encoder. `GFLOPs_fusion=0` means there is no fusion
module; it does NOT mean the complete single-encoder model has zero cost.

Run inside WSL, from `/root/projects/rsfusion-benchmark`:

```bash
# Configuration/resource verification only; no training (default).
.venv/bin/python tools/unimodal_benchmark.py --plan
# CPU real-data batch16 forward/backward structural checks; no experiment run.
.venv/bin/python tools/unimodal_benchmark.py --check --experiment whu_rgb --device cpu
# Explicit training: five serial runs, waits for the shared GPU queue lock.
.venv/bin/python tools/unimodal_benchmark.py --train --device cuda
# One run only:
.venv/bin/python tools/unimodal_benchmark.py --train --experiment potsdam_nir --device cuda
# Resume the interrupted pilot or formal phase from last.pt:
.venv/bin/python tools/unimodal_benchmark.py --train --experiment potsdam_nir --device cuda --resume
```

Training follows the existing runtime's genuine 1-epoch pilot receipt check,
then starts a fresh 100-epoch formal run. Pilot/test selection is separate:
the pilot does not evaluate the held-out test set. The user subsequently authorized skipping pilot: pass `--skip-pilot` to record that waiver and run only the 100 formal epochs.
All config/source/data/environment checkpoint locks and validation-selected
best checkpoint behavior are inherited from the existing runtime. The launcher
installs its integration only in its own process, adds its new source files
to its own source lock, and does not modify old experiment source files.

Configs: `configs/unimodal/*_seed100_b16.yaml`.
Results: `runs/unimodal_seed100_b16/<experiment>/{pilot,full}`.
Audit: `reports/unimodal_seed100_b16/`.
Tests: `.venv/bin/python -m pytest tests/test_unimodal_seed100_b16.py -q`.
Training has not been started by the code preparation task.

## User-authorized serial queue without pilot

```bash
.venv/bin/python -u tools/unimodal_benchmark.py --train --experiment all --device cuda --skip-pilot --wait-for-run-root runs/whu_capacity15_seed100_101_102_b16 --run-root runs/unimodal_seed100_b16_no_pilot
```

The launcher waits on the same flock held by the entire current WHU capacity15
queue, then requires that queue's progress.json status to be COMPLETED. If the
old queue failed or was interrupted, it stops instead of starting a new run.
The order is WHU RGB, WHU SAR, Potsdam RGB, Potsdam nDSM, Potsdam NIR.
To resume an interrupted new queue, repeat the command with `--resume`.
Completed experiments are skipped only after verifying receipt/config/source
and checkpoint hashes; interrupted experiments resume from last.pt.
