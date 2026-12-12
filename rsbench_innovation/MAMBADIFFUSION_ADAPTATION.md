# MambaDiffusion DCF/DS-S4 融合机制迁移

论文：A Mamba-Diffusion Framework for Multimodal Remote Sensing Image Semantic Segmentation，DOI 10.1109/LGRS.2024.3476269。
正确作者仓库：https://github.com/WenliangDu/MambaDiffusion ，锁定 fedb019149e95d5103eab6f3e1feec120e2c79f3。
用户所给 tyshiwo1/DiM-DiffusionMamba 是另一篇图像生成论文，未用作本实现来源。
本次已读官方摘要、作者README、配置及融合源码；未取得论文完整可读全文，不能声称逐公式核对全文。

## 公共五层条件

| 层 | 公共条件 | 本方法保留差异 |
|---|---|---|
| 输入 | WHU RGB3/SAR1，256裁剪，相同场景划分、归一化、标签和基础增强 | 作者原WHU配置RGBN4+SAR1改为公共RGB3+SAR1 |
| 模型 | 双独立标准ImageNet R18；接口64/128/256/512、步长4/8/16/32；同一FPN64 | 完整四阶段双向融合、状态空间、残差MLP、反馈与两路LN后相加 |
| 训练 | seed100、实际batch16累积1，AdamW lr1e-4/weight_decay0.01、poly0.9、100epochs、AMP/clip1；有效像素CE | 保留融合层的作者DropPath；不添加无来源的专属融合损失 |
| 执行 | 原innovation入口、预检与正式训练、来源/数据/配置锁定及相同恢复规则 | scan内部FP32 core；原torch CrossScan/Merge替代Triton索引；非重入activation checkpoint节省显存 |
| 输出 | 四尺度融合接公共FPN64，WHU7类；512影像四块256拼接；全测试集混淆矩阵mIoU/mF1/Kappa/OA；仅融合GFLOPs | 无扩散迭代、无额外推理头；全部实际执行的融合计算包含在成本中 |

## 保留的作者源码计算

- `FusionSS2D/FusionVSSBlock`：双路投影、DWConv3/SiLU、四方向扫描。自身前两方向与对方反向两方向拼接，用来生成delta/B/C；进入递推的u仍来自自身模态。双向独立调用，保留共享参数和源残差MLP。
- `FusionSS2Dv2/FusionVSSBlockv2`：双路分裂，独立状态空间递推，使用第一路z调制两路、两路结果相加；外部再反向调用，实现双路更新。没有擅自改成互补门控或均值。
- 作者融合层数完整保留：第一组[2,2,2,2]，第二组[2,2,4,2]，共18块。state=1，expand/ssm_ratio=2，MLP=4，dt_rank=ceil(C/16)。DropPath沿用作者代码对21层主干调度的切片（第一组0..0.21，第二组0..0.27），不擅自改用未被作者实际使用的dpr_fuse。
- 每阶段 `o_a+a`、`o_b+b` 的外残差保留，包括源码融合块自身已有残差；更新后送入下一R18阶段。独立LN后相加为本尺度输出，不能改成不反馈或均值。

## 必要适配与限制

1. 原VMamba两路编码器替换为公共R18，原128/256/512/1024融合宽度随宿主变为64/128/256/512。没有额外预训练模型。
2. 保留核心selective-scan递推，使用已验证CUDA core和FP32局部计算代替作者Oflex实现；保留源码CrossScan/Merge的索引与求和代替Triton，仅改变执行后端，不能声称原Oflex数值与速度一致。CPU正式前向拒绝近似替代。
3. 源码每个融合块的两次mixer调用都丢弃第二个输出。其第二路投影 `out_proj_b` 没有损失路径：仅冻结该投影，仍执行和计入其实际算术；其他参数正常训练。保留此不对称行为，不将推测的修复冒称为原文。
4. 原扩散分割管线、噪声/时间步/掩膜嵌入、DeformableHeadWithTime、neck和普通0.4辅助CE不接入。它们属于原论文完整框架贡献，但不属于本次只迁移融合机制的范围。故不能声称完整保留论文全部创新或复现其几何一致性/去噪效果。
5. 未得到论文全文，DCF/DS-S4名称对应官方摘要；源码两阶段具体行为逐路径核对，仍应在拿到全文后核对图示与公式。
6. GFLOPs沿用UNIFIED_INFERENCE_FMA2_V1_20261021，只输出GFLOPs_fusion，含72次实际scan调用。投影、归一化、门控、MLP及源中未被最终预测采用但确实执行的分支都计入。scan内部按已有串行参考公式估算，不是硬件指令计数。

方法ID：`mambadiffusion_r18_fpn64`。配置：`configs/innovation/resnet18/whu/full/mambadiffusion_r18_fpn64_seed100.yaml`。
这是作者源码的融合机制适配，不是DiM图像生成模型，也不是原论文完整扩散分割系统。
