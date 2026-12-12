# WHU-SAR-RGB Swin-T + FPN64

五个方法各配置 seed 100–104。沿用 `manifests/whu_regions` 的 RGB3/SAR1 场景留出、WHU 训练集归一化、7 类标签映射和数据指纹。训练使用对齐的 256×256 随机裁块，验证和测试使用 256×256 无重叠分块。

共享协议使用两路独立 ImageNet-1K Swin-T、原生四尺度 `96/192/384/768`、FPN64、AdamW、AMP 和 100 个正式训练 epoch。当前 WSL 配方为 microbatch 2、累积 8 步、有效 batch 16。ResNet-18 对照使用实际 batch 16、累积 1 步。梯度累积下的 BatchNorm 统计仍按 microbatch 计算。

| 方法 | 实现 |
| --- | --- |
| Concat | 每个尺度拼接两路，使用独立的 `1×1` 卷积执行 `2C → C`，将四个输出交给 FPN64。 |
| SA-Gate | 沿用 Potsdam 的四阶段门控。门控更新后的 RGB/SAR 分别进入下一阶段，该阶段的融合图进入 FPN64。 |
| CFFormer | FCM 校正后的两路分别进入 FFM 和各自的下一阶段。四组 FCM/FFM 禁用 autocast，输入、运算及输出均为 FP32。双 Swin-T 与 FPN64 随运行时 AMP。 |
| Sigma | 使用 CroMB、ConMB 和 12 个 CVSS 解码块，保留 FP32 CUDA core selective scan。 |
| MambaDiffusion | 使用 Potsdam 的 DCF/DS-S4 特征融合迁移，保留 FP32 CUDA core selective scan 和双路反馈，使用 FPN64 做语义分割。 |

CFFormer 的 `CFFORMER_FCM_FFM_FP32_CONTINUATION_V1` 与已完成的 WHU RGB+SAR ResNet-18 seed 101–104 的配置、精度声明和源锁一致。较早的 seed 100 记录使用 AMP，没有该 FP32 策略，且 AMP 初始缩放值不同。对照记录见 [seed 101](/root/projects/rsfusion-benchmark/runs/whu_rgb_sar_cfformer_refnet_sigma_ddhrnet_seed101_104_b16_no_pilot/full/cfformer_seed101/receipt.json)、[seed 102](/root/projects/rsfusion-benchmark/runs/whu_rgb_sar_cfformer_refnet_sigma_ddhrnet_seed101_104_b16_no_pilot/full/cfformer_seed102/receipt.json)、[seed 103](/root/projects/rsfusion-benchmark/runs/whu_rgb_sar_cfformer_refnet_sigma_ddhrnet_seed101_104_b16_no_pilot/full/cfformer_seed103/receipt.json)、[seed 104](/root/projects/rsfusion-benchmark/runs/whu_rgb_sar_cfformer_refnet_sigma_ddhrnet_seed101_104_b16_no_pilot/full/cfformer_seed104/receipt.json)和[早期 seed 100](/root/projects/rsfusion-benchmark/runs/whu_seed100_extra6_mrfs_attnfp32_pilot1_full100_20261103_213809_210679/full/cfformer_r18_fpn64/receipt.json)。

## WSL 运行命令

从项目根目录运行。将 `method` 改成 `concat`、`sagate`、`cfformer`、`sigma` 或 `mambadiffusion`，并为每个方法和 seed 使用独立目录。

```bash
method=sigma
seed=100
config="configs/whu_swin_t/${method}_seed${seed}.yaml"
root=runs/whu_swin_t

.venv/bin/python tools/innovation_benchmark.py --check --amp-step --device cuda:0 \
  --config "$config" --output "$root/preflight/${method}_seed${seed}.json"

.venv/bin/python tools/innovation_benchmark.py --train --pilot --device cuda:0 \
  --config "$config" --run-dir "$root/pilot/${method}_seed${seed}"

.venv/bin/python tools/innovation_benchmark.py --train --device cuda:0 \
  --config "$config" --run-dir "$root/full/${method}_seed${seed}" \
  --pilot-receipt "$root/pilot/${method}_seed${seed}/receipt.json"
```

`--amp-step` 读取真实训练数据并执行完整累积窗口，检查有限损失、有效标签、梯度和一次实际参数更新，同时记录 CUDA 峰值分配和保留显存。正式训练沿用项目已有的 pilot、断点和测试统计流程。

## WSL GPU 预检

2026-12-09 在 RTX 5060 Laptop GPU、PyTorch 2.8.0+cu128 上用 seed 100 的同一组 16 个 WHU 训练裁块验证。五个方法均完成一次 AMP 参数更新，均无跳步。

| 方法 | 峰值分配 GiB | 峰值保留 GiB | FP32 单样本推理扫描次数 |
| --- | ---: | ---: | ---: |
| Concat | 1.11 | 1.23 | 0 |
| SA-Gate | 1.09 | 1.22 | 0 |
| CFFormer | 1.73 | 1.84 | 0 |
| Sigma | 1.59 | 1.68 | 24 |
| MambaDiffusion | 3.45 | 3.51 | 72 |

推理输出均为 `[1, 7, 256, 256]`。显存为 PyTorch 分配器峰值，预检覆盖一个更新窗口。原始记录见 [GPU 预检](../../reports/whu_swin_t_preflight)。
