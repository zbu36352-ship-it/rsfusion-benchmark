# M2-DINO

**M2-DINO: Parameter-Efficient Multimodal Adaptation with Topology-Oriented Structural Fusion for Remote Sensing Image Segmentation**

M2-DINO is a parameter-efficient multimodal adaptation framework for remote sensing semantic segmentation. It uses the SAT-493M-pretrained distilled DINOv3 ViT-L/16 backbone, keeps most pretrained weights fixed, and trains a small subset of normalization/positional/RoPE-related parameters together with the inserted adaptation, fusion, and decoding modules.

> This repository is built on the official DINOv3 codebase and adapts it for multimodal remote sensing segmentation.

## Highlights

- **Parameter-efficient adaptation:** keeps most DINOv3 ViT-L/16 pretrained weights fixed and updates about 35.98M parameters; the complete M2-DINO inference model contains about 339.03M parameters.
- **Heterogeneous multimodal fusion:** introduces the Heterogeneous Multi-Modal Mixture-of-Experts (H-M3E) adapter for token-level routing among optical, auxiliary, and spatial experts.
- **Pyramid-level feature recalibration:** uses the Gated Lateral Module (GLM) to balance lateral DINO features and top-down semantic features through spatial gates.
- **Topology-oriented structural compensation:** injects gated stride-4 auxiliary structural cues through the Topology-Oriented Auxiliary Skip Connection (TASC). “Topology-oriented” denotes the preservation objective rather than explicit topological modeling.
- **Strong multimodal segmentation results:** achieves 57.50% mIoU on WHU-OPT-SAR, 69.19% mIoU on YESeg-OPT-SAR, and 67.12% mIoU on DW9c.

## Method Overview

M2-DINO takes an optical RGB image `X_rgb` and a registered auxiliary physical modality `X_aux`, such as SAR or NDVI. The model uses a dual-stream architecture:

1. The main branch feeds `X_rgb` into a largely fixed distilled DINOv3 ViT-L/16 backbone.
2. The auxiliary branch extracts stride-4, stride-8, and stride-16 physical features from `X_aux`.
3. H-M3E adapters are inserted after DINOv3 blocks 5, 11, 17, 20, 22, and 23 to perform token-level heterogeneous adaptation.
4. Multi-scale DINO features are collected from layers 5, 11, 17, and 23.
5. GLM builds a top-down decoder pyramid while reducing lateral/top-down feature suppression.
6. TASC injects gated stride-4 auxiliary structural features into the highest-resolution decoder level.
7. A lightweight segmentation head predicts the final semantic mask.

The full paper configuration uses a joint multiclass Cross-Entropy, Dice, and fixed-Sobel Boundary objective:

```text
L_seg = L_CE + 1.0 * L_Dice + 0.5 * L_Boundary
```

The public trainer defaults to `--loss_mode paper`; `--loss_mode ce` is kept only for legacy/diagnostic controls.

## Figures

### Motivation

![Motivation of M2-DINO](assets/fig1.png)

### Overall Architecture

![Overall architecture of M2-DINO](assets/fig2.png)

### Core Modules

![Dynamic routing and expert aggregation in H-M3E](assets/fig3.png)

![Cross-Spatial Dilated Fusion module](assets/fig4.png)

![Topology-Oriented Auxiliary Skip Connection architecture](assets/tasc-full.png)

### Qualitative Results and Visualizations

![Qualitative comparison on WHU-OPT-SAR](assets/whu.png)

![Qualitative comparison on YESeg-OPT-SAR](assets/yeseg.png)

![Qualitative comparison on DW9c](assets/dw9c.png)

![Expert predictions and dynamic routing weights](assets/expert_weights.png)

![Feature map visualization for TASC](assets/TASC.png)

![Trainable parameter, GFLOPs, and mIoU trade-off](assets/tradeoff_bubble.png)

## Main Results

### Region-based Segmentation Metrics

| Dataset | OA (%) | Kappa (%) | mIoU (%) |
| --- | ---: | ---: | ---: |
| WHU-OPT-SAR | 84.26 | 76.01 | 57.50 |
| YESeg-OPT-SAR | 85.62 | 78.01 | 69.19 |
| DW9c | 83.67 | 81.16 | 67.12 |

### Boundary and Thin-Object Metrics

The revision reports **Boundary-Region Accuracy (BR-Acc)** rather than calling a boundary-band classification statistic BF1. BR-Acc@2px measures semantic accuracy inside a 2-pixel GT-defined boundary region; Trimap IoU@3px is reported separately.

| Dataset | BR-Acc@2px (%) | Trimap IoU@3px (%) | Road IoU (%) |
| --- | ---: | ---: | ---: |
| WHU-OPT-SAR | **53.62** | **34.32** | **42.20** |

### Module Ablation on WHU-OPT-SAR

| Baseline | H-M3E | GLM | TASC | OA (%) | Kappa (%) | mIoU (%) |
| --- | --- | --- | --- | ---: | ---: | ---: |
| yes | no | no | no | 77.19 | 67.21 | 44.41 |
| yes | yes | no | no | 82.29 | 75.73 | 54.80 |
| yes | yes | yes | no | 82.88 | 75.91 | 56.85 |
| yes | yes | yes | yes | 84.26 | 76.01 | 57.50 |

### Complexity on WHU-OPT-SAR

| Method | Trainable Params (M) | GFLOPs | mIoU (%) |
| --- | ---: | ---: | ---: |
| DeepLabv3+ | 54.70 | 308.40 | 52.24 |
| SA-Gate | 62.50 | 165.12 | 55.08 |
| MCANet | 68.30 | 354.76 | 54.63 |
| CMFNet | 65.50 | 313.00 | 53.09 |
| RS3Mamba | 43.32 | 206.60 | 55.26 |
| FTransUNet | 85.20 | 180.84 | 55.42 |
| M2-DINO | 35.40 | 385.88 | 57.50 |

## Installation

Use Python 3.10/3.11 and a PyTorch build compatible with your CUDA runtime.

```shell
pip install -r requirements.txt
pip install -e .
```

The project uses a standard `src/` package layout. After `pip install -e .`, no manual `PYTHONPATH` setup is required.

## Data Preparation

M2-DINO expects registered multimodal image pairs and pixel-level semantic labels. A practical directory layout is:

```text
datasets/
  WHU-OPT-SAR/
    train/
      images/
      sar/
      labels/
    val/
      images/
      sar/
      labels/
  YESeg-OPT-SAR/
    train/{images,sar,labels}/
    val/{images,sar,labels}/
  DW9c/
    train/
    val/
```

Dataset protocols used in the paper:

| Dataset | Modalities | Patch Size | Fixed split used in the paper |
| --- | --- | ---: | --- |
| WHU-OPT-SAR | GF-1 optical + GF-3 SAR | 512 x 512 | 5600 train / 1400 val / no test |
| YESeg-OPT-SAR | optical + SAR | 256 x 256 | 2026 train / 205 val / no test |
| DW9c | optical + NDVI | 512 x 512 | 5190 train / 1023 val / no test |

WHU/YESeg results are fixed validation-split results, not independent-test estimates. DW9c uses a fixed random split rather than a geographically disjoint split. Its nine reported classes are **Other, Greenhouse, Farmland, Garden, Forest, Water, Road, Building, and Lake**. The legacy village-organized DW loader is retained only for source-data provenance and does not define the paper's 5190/1023 split.

RGB inputs are first converted to `[0,1]` and then normalized with the official SAT-493M statistics: `mean=(0.430, 0.411, 0.296)` and `std=(0.213, 0.156, 0.143)`. Prepared WHU/YESeg SAR intensity images are scaled from the nominal `0–255` range to `[0,1]`. DW9c NDVI is computed as `(NIR-Red)/(NIR+Red)` and clipped to `[-1,1]`.

## Training

The training entry point uses AdamW with warm-up + cosine annealing and layered learning rates. Defaults are batch size 8, weight decay 0.1, 100 epochs, base learning rate `1e-5`, and the paper CE+Dice+Boundary objective; newly introduced fusion/decoder modules use the 10x learning-rate group.

All training experiments reported in the paper use one unified protocol: a fixed 100-epoch budget, five epochs of linear warm-up followed by cosine annealing, no early stopping, no gradient clipping, and reporting of the checkpoint with the best validation mIoU over the 100-epoch trajectory. Set `--early_stop_patience 0` explicitly when reproducing this protocol.

```shell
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

The legacy `python train.py ...` command remains as a compatibility wrapper, but `tools/` is the recommended interface.

## Evaluation

After training, evaluate the final checkpoint with the same dataset protocol:

```shell
python tools/evaluate.py \
  --checkpoint <PATH/TO/M2_DINO_CHECKPOINT> \
  --dataset_type multimodal \
  --data_path <PATH/TO/WHU-OPT-SAR> \
  --dataset_config configs/datasets/whu_opt_sar.json \
  --split val
```

The revised paper reports OA, Kappa, mIoU, BR-Acc, Trimap IoU, and Road IoU. The module `src/m2dino/evaluation/topology_metrics.py` still contains BF1/fragmentation helpers for legacy/reference use, but they are not presented as the finalized revision metrics.

## Limitations

M2-DINO assumes that multimodal inputs are spatially registered. Cross-modal misalignment caused by different imaging mechanisms or temporal gaps may reduce the effectiveness of spatial routing and topology injection. Inference also still requires a full ViT-L/16 forward pass, so additional compression or distillation may be needed for strict edge deployment.

## Citation

If you find this repository useful, please cite:

```bibtex
@misc{m2dino2026,
  title = {M2-DINO: Parameter-Efficient Multimodal Adaptation with Topology-Oriented Structural Fusion for Remote Sensing Image Segmentation},
  author = {Anonymous Authors},
  year = {2026},
  note = {Code: https://github.com/hebi2000/M2-DINO}
}
```

M2-DINO is built on DINOv3. Please also consider citing DINOv3.

## Acknowledgements

This project builds on the DINOv3 implementation from Meta AI Research. We thank the DINOv3 authors for releasing the foundation model code and weights.

## License

This repository contains code adapted from DINOv3. The portions derived from DINOv3 are subject to Meta's official [DINOv3 License Agreement](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md).
