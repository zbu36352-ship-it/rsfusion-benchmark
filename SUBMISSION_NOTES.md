# 课程作业代码提交说明 · rsfusion-benchmark

> 对应论文：*When Does an Auxiliary Modality Help? A Same-Scene Benchmark for Remote Sensing Segmentation* (CVPR 2026)。
> 本说明梳理仓库中**与论文实现相关的代码**，并标明哪些运行结果/产物不随代码提交。

## 1. 论文实现概览

- **数据集**：WHU-OPT-SAR（RGB / SAR / NIR）、ISPRS Potsdam（RGB / nDSM / NIR）。同一数据集内 RGB、标签、场景划分在两种辅助输入之间保持一致（same-scene substitution）。
- **共享架构**：双流 ImageNet 预训练 ResNet-18（单通道辅助分支的首层权重由 RGB 三通道权重求和得到）→ 4 级特征 → 64 通道 FPN 分割头。
- **候选方法**：
  - 3 个简单基线：Concat、Add、Mean；
  - 12 个融合适配：ESANet-SE、SA-Gate、DDHRNet、DCIFNet、CMX、CFFormer、WHFNet、AFF-Net、MoBaNet、MambaDiffusion、REF-Net、Sigma；
  - 控制模型：RGB-only、Auxiliary-only、RGB+RGB（复制双流）。
- **训练协议**：100 epochs，有效 batch 16，AdamW（lr 1e-4，weight decay 0.01），poly 学习率衰减（指数 0.9），梯度裁剪阈值 1.0，256×256 随机裁剪，在有效像素上做交叉熵，5 个种子（100–104）。
- **评测**：按全测试集有效像素累计混淆矩阵计算 mIoU；分别统计融合路径与整网 FLOPs；配对种子差异的双侧 95% 配对 t 区间；按融合算力预算比较观测 Pareto 前沿。

## 2. 仓库代码地图（纳入提交）

| 路径 | 作用 | 论文对应 |
| --- | --- | --- |
| `rsbench/` | 共享数据读取、FPN 分割头、指标、基础融合注册 | 共享架构、评测指标 |
| `rsbench_innovation/` | 最终 benchmark 模型装配与 12 个融合适配实现（`model.py` / `runtime.py` / `flops.py` / `swin_host.py` 及各模块文件），**主入口包** | 12 个融合适配 + Concat 基线 |
| `rsbench_mechanism/`、`rsbench_mechanism_v2/` | `EncoderPair`/backbone、stage 基础块与依赖校验 | 共享双流编码器 |
| `rsbench_m/` | interaction 作者类来源封装 | CMX / SA-Gate / ASANet / PAD 等来源 |
| `rsbench_faithful/`、`rsbench_faithful_v2/` | 作者模块完整移植（含 ESANet vendor 代码） | ESANet-SE 等适配 |
| `rsbench_decision/` | 早期决策赛道移植（历史代码） | 探索性基线 |
| `rsbench_unimodal/`、`rsbench_unimodal_multiseed/` | RGB-only / Aux-only / RGB+RGB 控制模型 | 论文 3.2 节控制组 |
| `third_party/`、`third_party_m/`、`third_party_innovation/`、`third_party_decision/` | 附录 A 保留的作者原始模块源码与来源清单（manifest） | 12 个适配的原始模块 |
| `tools/` | CLI 入口、数据准备、审计与效率测量脚本 | 训练 / 检查 / FLOPs 入口 |
| `configs/` | 各数据集、方法、种子的配置（超参与论文一致） | 4 个 setting × 15 个候选 |
| `tests/` 及 `tests_*` | 单元测试与模块等价性测试 | 实现校验 |
| `README.md`、`VALIDATION.md`、`requirements.txt`、`requirements.lock.txt` | 项目说明、校验记录、依赖清单 | 环境复现 |

### 12 个融合适配 ↔ 源码对照

| 论文方法 | 注册 method ID | 实现 / 第三方源码位置 |
| --- | --- | --- |
| ESANet-SE | `esanet_se_r18_fpn64` | `rsbench_faithful_v2/esanet.py`、`third_party_m/interactions/` |
| SA-Gate | `sagate_r18_fpn64` | `third_party_m/interactions/sa_gate/` |
| DDHRNet | `ddhrnet_r18_fpn64` | `third_party_innovation/five_1031/ddhrnet/` |
| DCIFNet | `dcifnet_r18_fpn64` | `third_party_innovation/five_1031/dcifnet/` |
| CMX | `cmx_r18_fpn64` | `third_party_m/interactions/cmx/` |
| CFFormer | `cfformer_r18_fpn64` | `third_party_innovation/four_1031/cfformer/` |
| WHFNet | `whfnet_r18_fpn64` | `third_party_innovation/whfnet/` |
| AFF-Net | `affnet_r18_fpn64` | `third_party_innovation/frequency_1102/affnet/` |
| MoBaNet | `mobanet_r18_fpn64` | `third_party_m/specialized/mobanet/` |
| MambaDiffusion | `mambadiffusion_r18_fpn64` | `third_party_innovation/mambadiffusion/` |
| REF-Net | `refnet_r18_fpn64` | `third_party_innovation/refnet/` |
| Sigma | `sigma_r18_fpn64` | `third_party_innovation/sigma/` |

- Concat 基线：`rsbench_innovation/baseline.py`。
- Add / Mean：共享 host 上的逐元素相加 / 均值融合，配置与早期实现见 `rsbench/`。

### 主要 CLI 入口

- 融合 benchmark：`tools/innovation_benchmark.py`（`--list / --check / --train / --profile / --flops`）。
- 控制模型（单流 / 复制双流）：`tools/unimodal_multiseed_benchmark.py`。
- 数据清单准备与审计：`tools/prepare_*.py`、`tools/audit_*.py`、`tools/verify_*.py`。

## 3. 已排除：运行结果 / 产物 / 数据（不提交）

| 排除项 | 内容 | 原因 |
| --- | --- | --- |
| `runs/`、`work/` | 训练输出、checkpoint、日志、中间结果 | 运行产物，非代码 |
| `reports/` | 实验报告、数据指纹、统计导出 | 结果侧产物 |
| `artifacts/` | backbone 权重（`.pth`） | 模型权重，体积大且可重训 |
| `manifests/` | 数据划分 CSV 与指纹 | 数据侧清单，本地保留 |
| `.venv/` | Python 虚拟环境 | 由依赖清单重建 |
| `.mechanism_deps/` | selective_scan 的 `.so/.o/ninja` 编译缓存 | 可重建的编译产物 |
| 顶层 `*.log`、`*.zip`、`*.pt` | 日志、压缩包、权重 | 运行产物 |
| `__pycache__/`、`.pytest_cache/` | Python / 测试缓存 | 自动生成 |

> 一次性迁移/补丁脚本（如 `potsdam_swin_t_patch.py`、`work_build_*.py`、`run.pre_resume_*.py`）属于开发过程产物，未被运行时引用，可按需剔除；是否保留不影响论文复现。

## 4. 本地复现要点

```bash
# 1) 安装依赖
pip install -r requirements.txt        # 或 requirements.lock.txt 锁定版本

# 2) 准备数据集与 manifests，按实际路径更新 configs/*.yaml|json

# 3) 结构 / 梯度检查（不产出排名结果）
python tools/innovation_benchmark.py --check --config configs/whu_swin_t/sigma_seed100.yaml --device cuda

# 4) 正式训练
python tools/innovation_benchmark.py --train --config configs/whu_swin_t/sigma_seed100.yaml \
    --run-dir runs/whu_sigma_seed100 --device cuda

# 5) 效率 / FLOPs 测量
python tools/innovation_benchmark.py --flops --config configs/... --device cuda

# 控制模型（单流 / 复制双流）
python tools/unimodal_multiseed_benchmark.py --train --seed 101 --device cuda
```

## 5. 提交前检查与合规提醒

- **第三方源码许可证**：`third_party*` 保留了原作者模块代码，仓库 README 已记录许可证未核实状态。公开仓库需保留各方法的 LICENSE 与来源声明，**不要宣称已复现原论文精度**；本仓库描述的是"统一 host 上的融合适配移植"。
- **数据本体不上传**：遥感影像 / 高程数据不随仓库发布；`manifests/` 仅为划分清单，已默认排除。
- **隐私排查**：提交前确认配置、脚本中不含个人隐私、内网地址、账号或密钥。
- **体积**：纳入提交的代码约 26 MB，无超过 10 MB 的单文件，符合 GitHub 普通仓库限制。
