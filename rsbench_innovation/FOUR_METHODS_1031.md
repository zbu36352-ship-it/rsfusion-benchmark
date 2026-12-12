# TAFFN / MRFS / MIEFNet / CFFormer：公共框架融合机制适配

日期：2026-10-31，TAFFN于2026-11-14更新为论文公式重建版。结论限定为声明变体的融合机制迁移，不能解释为原论文整网复现、原任务排名或已完成精度实验。

## 交付位置与执行状态

开发副本：`/root/projects/rsfusion-five-20261031`。目标：`/root/projects/rsfusion-benchmark`。
主目录有锁定源码的正式训练，故当前先在副本实现、验证。主目录的源码安装由 `tools/install_five_1031.py` 等待既有串行训练释放锁后执行；先逐项检查 WHU / Potsdam 的 CUDA AMP 实际 batch16 单次更新，再校验安装清单、复制源码并运行回归测试；失败则拒绝安装或回滚。它不会启动新一轮正式训练。

当前状态以目标目录 `reports/five_1031_integration/status.json` 为准，不能把 CPU 检查通过写成 GPU 检查通过，也不能把等待安装写成主目录已经完成安装。

## 五层公共条件

| 层级 | 公共条件与披露 |
|---|---|
| 输入 | RGB3 + 辅助1，空间对齐，256裁剪，种子/epoch/索引确定的配对增强；WHU 为 RGB+SAR，七类，原标签0/255忽略；Potsdam 为 RGB+nDSM，六类，255忽略。二者不能强称相同物理模态。MRFS 只在图像融合辅助头中复制辅助通道并反归一化；公共输入仍是3+1。MIEFNet 不补造近红外。 |
| 模型 | 独立标准双 ResNet18，固定 SHA256 的 ImageNet 权重；单通道首卷积由RGB权重沿通道求和。主干块与公共 FPN64 没有替换；四尺度64/128/256/512，步长4/8/16/32。融合模块、图模块和接口均从头初始化并计入参数/成本。 |
| 训练 | WHU/Potsdam 共8份 full 配方：实际 batch16，累积1，seed/init_seed100，100epochs，AdamW1e-4，wd0.01，poly0.9，clip1，AMP初始scale1024；主任务CE。MRFS另保留图像融合专属损失。没有启动100轮训练，也没有据结构检查宣称精度。 |
| 执行 | 原公共入口、配置/源码/数据/环境锁、epoch恢复、数据顺序和记录规则。TAFFN/CFFormer仅按query切块完整注意力并在训练重算，保留全部key/value。MIEFNet图分支FP32避免距离排序的半精度溢出；MRFS图像损失FP32。均写入方法元数据。 |
| 输出 | 四尺度融合特征送入同一个FPN64，输出原输入尺寸类别logits。WHU7类、Potsdam6类；验证集mIoU选模，256不重叠分块拼图，整个评估集一个混淆矩阵，mIoU/mF1/OA/Kappa，小数；训练完成才评估测试集。MRFS额外图像计算保留，但公共推理返回值仅为分割logits。 |

## 1. TAFFN

2026-11-14当前变体：`PAPER_TRIPLET32_SAR_SPATIAL_OPTICAL_V2`。论文为Triplet Attention Feature Fusion Network for SAR and Optical Image Land Cover Classification，IGARSS2021，DOI10.1109/IGARSS47720.2021.9555126。公开参考为Xz-Alan/TAFFN提交`0fbbeebbc14b8a19b0b200b15cebfc8f1602803c`，不声称作者官方身份，third_party锁定字节保持原样。

`PaperSARSpatialAttention/PaperTriplet`按论文式(1)–(5)重建：`AS=softmax(QS^T KS)`；`ES=alpha FS AS^T`；`AO=softmax(FO FO^T)`；`EO=beta AO FO`；`EC=gamma FO AS^T`。三个标量独立且零初始化；ES和EC共享同一SAR空间注意力。删除旧路径额外自乘、CAM行最大值反转、注意力输出残差、自路平均及额外BN/Mish/dropout。

每个R18尺度投影到32通道，`concat(ES+EO,EC)`形成64通道，再1x1恢复公共宽度，保留空间网格接FPN64。原9x9 patch分类的五层嵌入和GAP/FC由公共宿主/预测头替代，无编码反馈。SAR Q/K选用3x3、dilation2、padding2、biasTrue、32->32；原文未完整给出这些卷积超参数，此设置是显式重建选择。

式(3)(4)将CxC通道注意力的索引上限写为M，当前按维度沿被关注通道归一化；原训练/初始化和各层宽度也不完整。因此不能声称整网仅有一个未知量。内部宽32、公共CE/ImageNet双R18与密集接口均为明确适配选择。

空间query分块256、保留全部key；合并两路值共享AS，训练checkpoint精确重算。矩阵乘法与softmax为局部FP32，之后恢复接口精度。所有新执行运算纳入融合成本；`pam`模块路径仍供重计算预算归属使用。

独立完整矩阵公式验证前向和全部输入/参数梯度，含B1/B2、矩形网格及checkpoint；单点光学输入在均匀SAR关系下向其他位置传播，验证式(5)并非逐元素乘法。旧`PUBLIC_TRIPLET32_DENSE4_V1`配置由validator拒绝。WHU、Potsdam、Potsdam RGB-NIR三份配置同步当前variant。历史训练权重/精度/receipt不重标，修正版需要新训练和计数/测速。

## 2. MRFS

源：[HaoZhang1018/MRFS](https://github.com/HaoZhang1018/MRFS)，commit `aef3141a44b940edb147b5ee55a6749bc1fb0e53`。
论文：[CVPR2024](https://openaccess.thecvf.com/content/CVPR2024/html/Zhang_MRFS_Mutually_Reinforcing_Image_Fusion_and_Segmentation_CVPR_2024_paper.html)，Mutually Reinforcing Image Fusion and Segmentation。
明确选用发布仓库的 `MFNet/` 配方，避免跨数据集配置的损失差异被隐藏。

核心路径全部执行：

1. 四个 IGMAVC：联合通道/空间注意力和互补门控校正两路特征；校正后的两路分别进入下一编码尺度。
2. 四个 PCASC：严格按 self1 → cross2from1 → self2 → cross1from2 的循环次序生成语义特征，不简化成并行两次cross。
3. 保留八个模态/尺度特征的CNN图像融合分支。每个特征投影16通道，上采样到输入尺寸，再拼接两路原图，输出三通道融合图。
4. 保留图像融合损失：`0.1 * (0.5*intensity_L1 + 0.2*gradient_L1 + chroma_L1)`。参考光学图使用gamma0.5，辅助图使用contrast1.7；Sobel x/y目标取带符号梯度的逐元素最大值，与源码相同。色度系数和目标也保留。

适配：MiT改为双R18，PCASC heads1/2/4/8（原MiT第三尺度宽度320、5heads改为256、4heads），SR8/4/2/1。分割预测头由公共FPN替代。辅助输入仅在图像分支复制为3通道。使用各数据集既有mean/std反归一化到单位范围，给图像分支与损失使用，公共编码器的归一化输入不变。源码Mask只标记人工crop-padding；当前256从真实512裁剪不补边，故取全1，**不是用语义void标签替代paddingMask**。硬编码.cuda改为随输入设备，损失明确FP32。独立测试与原始FusionLoss直接对照数值及融合图梯度。

保留判断：**IGMAVC、PCASC、双流反馈、图像辅助分支和专属损失保留**；但红外成像任务变为SAR/nDSM，其gamma/contrast/色度目标不再具有原红外任务的物理含义，不能称原域训练体系完整复现。

图像头在推理也执行，故其参数、全分辨率上采样、卷积及反归一化成本都计入融合GFLOPs和实际全模型时延。训练图像损失前向另给成本账本，不把它当推理算量，也不漏记额外训练目标。

## 3. MIEFNet

源：[JunyuFan/MIEFNet](https://github.com/JunyuFan/MIEFNet)，commit `b4c127d6241ad6564a8e188d173ad0df32176cbd`。
论文：Elevation Information-Guided Multimodal Fusion Robust Framework for Remote Sensing Image Segmentation，LGRS2024，DOI10.1109/LGRS.2024.3350593。README仍写code将发布，但提交内已有模型文件；按实际文件核查。

原模型将RGB+近红外输入ResNeXt，将DSM输入ViG，并通过关系交互、Transformer融合编码及递推解码整合。

保留的实际计算：

- ViG的6个动态图Grapher+FFN块：动态KNN，MaxRelative图卷积，k=[12,14,16,19,21,24]，dilation=[1,1,1,1,2,2]，drop_path从0到0.3；位置参数32×32按真实深层尺寸插值。
- 512通道RelationAwareFusion，r32形成32×32通道关系，两个零初始化可学习门控；严格保留源码 `(c_feat,s_feat)` 返回顺序及调用赋值，不根据变量名猜测后交换回去。
- 原双流Transformer depth1、8heads、固定64×64sin/cos位置编码的插值、独立QKV/跨value交互。源码在注意力后执行 `x=x+drop_path(x)` 的特殊残差形式照实保留，未默改成标准残差。
- 三个逐级DSM递推分支及三次FFM，保留原交叉上下文和channel embedding。三次解码中间状态以及最深联合状态组成四尺度公共输出，而不是四个独立FFM。

必要改动：RGB+NIR的ResNeXt换为RGB R18，不虚构NIR；DSM的ViG原始图像Stem换成辅助R18，6个图模块移到辅助C4之后。从原始高度直接建模变为从R18特征建图，是结构适配，不等价于原图编码器。WHU的SAR也不是高度。图分支用FP32。删去源RelationAwareFusion中从未被forward调用的context_head/smooth，以免出现假参数和无梯度分支；其余融合核心保留。einops四个reshape表达式机械转成reshape/transpose，无新增依赖。最后普通分割分类头换FPN64，必要的递推融合解码保留并计入融合成本。

保留判断：**部分保留，不能写关键创新整体完全保留**。六图块、关系交互、Transformer和递推融合仍在；三模态输入、原始DSM图编码器及高度引导的完整信息来源无法在固定双输入/双R18中原样迁移。WHU是进一步的跨物理模态迁移。本适配用明确variant标识，不能与原MIEFNet结果直接排名。

## 4. CFFormer

源：[masurq/CFFormer](https://github.com/masurq/CFFormer)，commit `eee03787af4138607181e1f56cb98f07a6858b85`。
论文：CFFormer: A Cross-Fusion Transformer Framework for the Semantic Segmentation of Multisource Remote Sensing Images，TGRS2025，DOI10.1109/TGRS.2024.3507274。
注意与同名医学图像CFFormer区分。

仓库存在重要接线差异：`dual_segformer.py` 实际导入 `net_utils.py` 的CMX式模块，专门FCM/FFM导入被注释。本次采用 **`models/new_model/encoders/CNN/dual_resnet.py` 已实际接通的 `modules.py` 路径**，不把默认另一支模块冒称论文新机制。

保留：

- FCM先空间校正，再从已校正特征提取通道校正；通道权重含mean/std/max三个统计。两个可学习权重经ReLU和和归一化，两路均由对方特征校正。
- FFM将两路投影为local/context分支，双向Q与另一模态KV注意力，保留depthwise空间缩减、两路残差归一化、通道嵌入及残差卷积。
- 四尺度FCM→FFM；FCM校正的两路状态继续进入下一个标准R18阶段。FFM只产生公共输出，不擅自新增FFM输出到主干的反馈。
- 按源resnet18构造实参位置核对：heads=[1,2,4,8]，reduction=[1,1,1,2]，SR默认=[8,4,2,1]。不是把heads、reduction、SR的实参顺序混用。

改动：保留标准双独立R18和公共FPN；完整query注意力按256切块/训练重算，全部key/value不变，无空间近似。测试与源CrossAttention在SR1/2下的数值及全部梯度一致。

保留判断：**所选作者ResNet分支的FCM/FFM和反馈拓扑保留**。不声称复现原Transformer主干、预训练、原数据输入通道和论文整网训练设置。

## 成本、验证与后续训练

`GFLOPs_fusion`采用batch1、256、FP32、FMA=2，仅计融合、必要接口和附加分支，不包括公共双R18/FPN。MIEFNet所有图块与递推解码计入。比较、索引和内存移动按公共口径不计浮点数；KNN距离的浮点计算计入。新双三次插值采用明确的可分离4tap参考估计（35E加权和+48BHW权重生成+坐标运算），标记THEORETICAL_ESTIMATE，并保留逐算子账本；不存在不支持算子被静默当0的情况。

TAFFN/CFFormer训练重算的额外注意力前向给出独立估计，不能称一次推理GFLOPs就是完整训练成本。全模型时延应依公共流程测量（batch1、warmup20、repeat100），本轮资源仍被正式训练使用，不伪造GPU时延。

检查文件：`tests_innovation/test_four_1031.py`（源码对照、全部梯度、反馈拓扑、真实构造参数、配置约束、计数规则）；真实数据检查结果：`reports/five_1031/{whu,potsdam}_{taffn,mrfs,miefnet,cfformer}_check.json` 与对应 `_gflops.json`。每个检查是实际batch16的一次前向、CE+专属目标、反向、梯度检查、裁剪和AdamW更新，再验证一幅影像分块拼图输出；不产生精度结论，不访问测试集，不保存训练检查点。

正式启动前仍按公共检查流程执行；配方的PILOT_REQUIRED状态不因一次CPU结构检查而自动改成可报告精度实验完成。
