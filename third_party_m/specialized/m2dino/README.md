# M2-DINO

> **面向遥感语义分割的参数高效多模态适配与拓扑导向结构融合框架**
> *Parameter-Efficient Multimodal Adaptation with Topology-Oriented Structural Fusion for Remote Sensing Image Segmentation*

[English](README_EN.md) | **中文**

M2-DINO 是一个面向**多模态遥感语义分割**的参数高效适配框架。模型以 **SAT-493M 预训练的蒸馏版 DINOv3 ViT-L/16** 为视觉基础模型，固定大部分预训练权重，同时保留少量 normalization / positional/RoPE-related 参数与新增适配、融合、解码模块参与训练，用于融合光学影像与 SAR、NDVI 等辅助物理模态。

本项目基于官方 DINOv3 代码构建，并针对多源遥感图像的密集预测任务进行了适配。

---

## ✨ 核心亮点

- **参数高效微调**：固定大部分 DINOv3 ViT-L/16 预训练权重，仅优化约 **35.98M** 参数；完整 M2-DINO 推理模型约 **339.03M** 参数。
- **异构多模态专家融合**：提出 **H-M3E（Heterogeneous Multi-Modal Mixture-of-Experts）**，通过动态路由机制在光学、辅助模态与空间专家之间进行自适应特征选择与融合。
- **金字塔特征动态校准**：提出 **GLM（Gated Lateral Module）**，利用门控机制平衡 DINO 横向特征和自顶向下语义特征，缓解多尺度融合过程中的特征抑制问题。
- **拓扑导向结构补偿**：提出 **TASC（Topology-Oriented Auxiliary Skip Connection）**，将高分辨率辅助结构特征直接注入解码端。这里的 topology-oriented 指结构保持目标，并不表示显式拓扑建模。
- **多数据集验证**：在 WHU-OPT-SAR、YESeg-OPT-SAR 和 DW9c 上分别取得 **57.50%、69.19% 和 67.12% mIoU**。

---

## 🧠 方法概览

M2-DINO 接收一幅光学 RGB 图像 `X_rgb` 和与其空间配准的辅助物理模态 `X_aux`（如 SAR、NDVI），整体采用双分支结构：

1. **光学主分支**：RGB 图像输入大部分权重固定的 DINOv3 ViT-L/16，提取具有强语义表达能力的视觉特征。
2. **辅助模态分支**：针对 SAR、NDVI 等物理模态提取 stride-4、stride-8 和 stride-16 多尺度结构特征。
3. **H-M3E 适配器**：在 DINOv3 第 5、11、17、20、22、23 个 Block 后进行异构专家动态路由与轻量化跨模态适配。
4. **多层特征提取**：从第 5、11、17、23 层构建多尺度 DINO 特征。
5. **GLM 金字塔解码**：动态调节横向特征与高层语义信息之间的融合强度。
6. **TASC 结构补偿**：将 stride-4 高分辨率辅助结构特征注入最高分辨率解码层。
7. **分割预测头**：输出最终像素级语义分割结果。

论文完整配置使用多类别 Cross-Entropy、Dice 与固定 Sobel Boundary 联合目标：

```text
L_seg = L_CE + 1.0 * L_Dice + 0.5 * L_Boundary
```

公开训练入口默认 `--loss_mode paper` 使用上述目标；`--loss_mode ce` 仅保留给历史/诊断控制实验。

---

## 🏗️ 整体框架

![M2-DINO Overall Architecture](assets/fig2.png)

M2-DINO 的设计重点并不是对 DINOv3 进行全量微调，而是利用预训练视觉基础模型已有的通用表征能力，通过**轻量适配器 + 多模态专家路由 + 拓扑导向结构补偿**完成遥感场景迁移。

### 三个核心模块

| 模块 | 主要作用 | 解决的问题 |
| --- | --- | --- |
| **H-M3E** | 动态选择并聚合光学、辅助模态与空间专家 | 异构模态之间统计分布不同、融合方式固定 |
| **GLM** | 门控调节横向特征与自顶向下语义特征 | 多尺度融合时低层细节或高层语义被抑制 |
| **TASC** | 注入高分辨率辅助结构信息 | 道路、细长目标断裂以及边界模糊 |

### H-M3E：异构多模态混合专家

![H-M3E](assets/fig3.png)

H-M3E 根据当前输入特征动态产生路由权重，使不同区域可以选择更合适的专家。例如，纹理和光谱信息更可靠时可侧重光学专家，而结构信息明显时可增强辅助模态或空间专家的贡献。

### 多尺度空间特征建模

![Cross-Spatial Dilated Fusion](assets/fig4.png)

通过不同感受野建模局部与上下文信息，使模型能够同时兼顾小目标、复杂边界和大尺度地物区域。

### TASC：拓扑导向辅助跳跃连接

![TASC](assets/tasc-full.png)

TASC 将辅助分支的高分辨率结构信息以门控方式注入解码器，重点恢复在高层语义特征中容易丢失的细粒度空间结构。

---

## 📊 主要实验结果

### 区域分割指标

| 数据集 | OA (%) | Kappa (%) | mIoU (%) |
| --- | ---: | ---: | ---: |
| WHU-OPT-SAR | 84.26 | 76.01 | **57.50** |
| YESeg-OPT-SAR | 85.62 | 78.01 | **69.19** |
| DW9c | 83.67 | 81.16 | **67.12** |

### 边界与细长目标指标

修订稿采用 **Boundary-Region Accuracy (BR-Acc)**，而不是将区域内分类准确率误称为 BF1。BR-Acc@2px 在 GT 语义边界膨胀 2 像素形成的区域内计算分类准确率；Trimap IoU@3px 独立计算 3 像素边界带中的前景类 IoU。

| 数据集 | BR-Acc@2px (%) | Trimap IoU@3px (%) | Road IoU (%) |
| --- | ---: | ---: | ---: |
| WHU-OPT-SAR | **53.62** | **34.32** | **42.20** |

### WHU-OPT-SAR 模块消融

| Baseline | H-M3E | GLM | TASC | OA (%) | Kappa (%) | mIoU (%) |
| --- | --- | --- | --- | ---: | ---: | ---: |
| ✓ |  |  |  | 77.19 | 67.21 | 44.41 |
| ✓ | ✓ |  |  | 82.29 | 75.73 | 54.80 |
| ✓ | ✓ | ✓ |  | 82.88 | 75.91 | 56.85 |
| ✓ | ✓ | ✓ | ✓ | **84.26** | **76.01** | **57.50** |

### 参数量与计算复杂度

| 方法 | 可训练参数 (M) | GFLOPs | mIoU (%) |
| --- | ---: | ---: | ---: |
| DeepLabv3+ | 54.70 | 308.40 | 52.24 |
| SA-Gate | 62.50 | 165.12 | 55.08 |
| MCANet | 68.30 | 354.76 | 54.63 |
| CMFNet | 65.50 | 313.00 | 53.09 |
| RS3Mamba | 43.32 | 206.60 | 55.26 |
| FTransUNet | 85.20 | 180.84 | 55.42 |
| **M2-DINO** | **35.40** | 385.88 | **57.50** |

![Trade-off](assets/tradeoff_bubble.png)

---

## 🖼️ 可视化结果

### WHU-OPT-SAR

![WHU-OPT-SAR qualitative results](assets/whu.png)

### YESeg-OPT-SAR

![YESeg-OPT-SAR qualitative results](assets/yeseg.png)

### DW9c

![DW9c qualitative results](assets/dw9c.png)

### 专家预测与动态路由权重

![Expert weights](assets/expert_weights.png)

### TASC 特征可视化

![TASC feature visualization](assets/TASC.png)

---

## ⚙️ 环境安装

推荐使用 Python 3.10/3.11，并在与 CUDA 匹配的 PyTorch 环境中安装本项目。

```bash
pip install -r requirements.txt
pip install -e .
```

项目采用标准 `src/` package layout，执行 `pip install -e .` 后无需额外设置 `PYTHONPATH`。

---

## 📁 数据准备

M2-DINO 需要完成空间配准的多模态图像对，以及对应的像素级语义标签。推荐的数据组织形式如下：

```text
datasets/
├── WHU-OPT-SAR/
│   ├── train/
│   │   ├── images/
│   │   ├── sar/
│   │   └── labels/
│   └── val/
│       ├── images/
│       ├── sar/
│       └── labels/
├── YESeg-OPT-SAR/
│   ├── train/{images,sar,labels}/
│   └── val/{images,sar,labels}/
└── DW9c/
    ├── train/
    └── val/
```

| 数据集 | 模态 | Patch 大小 | 论文使用的固定划分 |
| --- | --- | ---: | --- |
| WHU-OPT-SAR | GF-1 光学 + GF-3 SAR | 512 × 512 | 5600 train / 1400 val / no test |
| YESeg-OPT-SAR | 光学 + SAR | 256 × 256 | 2026 train / 205 val / no test |
| DW9c | Optical + NDVI | 512 × 512 | 5190 train / 1023 val / no test |

WHU/YESeg 的报告结果均为固定 validation-split 结果，不应表述为 independent-test performance。DW9c 为私有数据集，其论文划分是固定随机划分而非 geographic-disjoint split；九类为 **Other, Greenhouse, Farmland, Garden, Forest, Water, Road, Building, Lake**。仓库中保留的旧 village-organized DW loader 仅用于数据来源整理/溯源，不定义论文 5190/1023 划分。

RGB 首先转换到 `[0,1]`，随后采用 SAT-493M 官方统计量归一化：`mean=(0.430, 0.411, 0.296)`、`std=(0.213, 0.156, 0.143)`。WHU/YESeg 的 prepared SAR intensity 由 nominal `0–255` 缩放到 `[0,1]`；DW9c 的 NDVI 按 `(NIR-Red)/(NIR+Red)` 计算并截断到 `[-1,1]`。

---

## 🚀 模型训练

当前训练入口使用 AdamW、warm-up + cosine annealing，并支持预训练可训练参数与新增模块的分层学习率。默认 batch size 为 8、weight decay 为 0.1、100 epochs、基础学习率 `1e-5`，新增融合/解码模块使用 10× 学习率；默认损失为论文的 CE+Dice+Boundary。

论文报告的所有训练实验均采用统一协议：固定训练 100 epochs，前 5 epochs 进行线性 warm-up，随后使用 cosine annealing；不使用 early stopping 和 gradient clipping，并以 100-epoch 训练过程中 validation mIoU 最佳的 checkpoint 进行报告。复现实验时请显式设置 `--early_stop_patience 0`。

训练命令示例：

```bash
python tools/train.py \
  --dataset_type multimodal \
  --data_path <PATH/TO/WHU-OPT-SAR> \
  --dataset_config configs/datasets/whu_opt_sar.json \
  --weights_path <PATH/TO/DINOV3_VITL16_WEIGHTS> \
  --save_dir outputs/whu/main \
  --num_epochs 100 \
  --lr 1e-5 \
  --early_stop_patience 0 \
  --loss_mode paper
```

旧的 `python train.py ...` 入口仍保留为兼容包装，但推荐统一使用 `tools/` 下的命令入口。

---

## 🔍 模型评估

```bash
python tools/evaluate.py \
  --checkpoint <PATH/TO/M2_DINO_CHECKPOINT> \
  --dataset_type multimodal \
  --data_path <PATH/TO/WHU-OPT-SAR> \
  --dataset_config configs/datasets/whu_opt_sar.json \
  --split val
```

当前实验报告的主要评价指标包括：

- **区域精度**：OA、Kappa、mIoU
- **边界质量**：BR-Acc、Trimap IoU
- **细长目标能力**：Road IoU

`src/m2dino/evaluation/topology_metrics.py` 中仍保留 BF1/fragmentation 的 legacy/reference helper，但修订论文不再把它们作为最终报告指标。

---

## ⚠️ 当前限制

M2-DINO 默认不同模态之间已经完成空间配准。由于不同传感器成像机制、分辨率以及采集时间存在差异，明显的跨模态错位仍可能影响动态路由与拓扑特征注入效果。

同时，虽然模型显著降低了**可训练参数量**，推理阶段仍然需要执行完整的 ViT-L/16 前向传播，因此 GFLOPs 和显存开销并不会按照可训练参数比例同步下降。后续可进一步研究蒸馏、骨干压缩或轻量化推理方案。

---

## 📚 引用

如果本项目对你的研究有所帮助，欢迎引用：

```bibtex
@misc{m2dino2026,
  title  = {M2-DINO: Parameter-Efficient Multimodal Adaptation with Topology-Oriented Structural Fusion for Remote Sensing Image Segmentation},
  author = {Anonymous Authors},
  year   = {2026},
  note   = {Code: M2-DINO}
}
```

本项目基于 DINOv3 构建，在使用时也请同时引用 DINOv3 原论文。

---

## 🙏 致谢

本项目建立在 Meta AI Research 发布的 DINOv3 代码与预训练模型基础之上，感谢 DINOv3 作者对视觉基础模型社区的贡献。

---

## 📄 License

本仓库包含基于 DINOv3 改编的代码；其中源自 DINOv3 的部分受 Meta 官方 [DINOv3 License Agreement](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) 约束。
