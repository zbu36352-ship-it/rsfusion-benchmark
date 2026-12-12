# Single modality seeds101/102/103/104

Run from VS Code WSL Bash:

```bash
cd /root/projects/rsfusion-benchmark
bash tools/run_unimodal_seed101_104_no_pilot.sh
```

20 serial formal experiments; no pilot. Each seed runs WHU RGB, WHU SAR,
Potsdam RGB (shared), Potsdam nDSM, Potsdam NIR, then advances to the next seed.
Both seed and init_seed use the selected seed. Actual batch16, accumulation1,
100 epochs and all other dataset/model/training hyperparameters match seed100.
The launcher waits on the existing shared GPU lock if another queue owns it.
A failed experiment stops the shell queue. --resume allows the same command to
skip verified completed experiments and resume interrupted ones from last.pt.
Each seed has its own runs/unimodal_seed<seed>_b16_no_pilot directory.
The seed100 source and configuration files are untouched.

Plan only: `.venv/bin/python tools/unimodal_multiseed_benchmark.py --plan --seed 101 --skip-pilot`.
No training was started when preparing these commands.
