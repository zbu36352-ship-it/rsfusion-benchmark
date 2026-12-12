# MFNet、MoBaNet、M²-DINO 在统一基准中的适配说明

本文件描述融合机制迁移，不声称复现三篇论文的完整基础模型系统。

公共协议：`INNOVATION_R18_FPN64_HOSTWIDTH_CSE_V2`。
计算量协议：`UNIFIED_INFERENCE_FMA2_V1_20261021`，只输出 `GFLOPs_fusion`。

## 五层公共条件

| 层级 | 本次执行条件 |
|---|---|
| 输入 | WHU RGB3+SAR1，配准，训练随机256裁剪与相同翻转；相同train/val/test场景划分、标签映射与归一化；原标签0/255忽略，1..7映射到0..6 |
| 模型 | 双独立标准ResNet18，相同ImageNet权重；SAR首卷积求和迁移；不改BasicBlock内部；四尺度接口64/128/256/512、步长4/8/16/32；同一FPN64 |
| 训练 | seed=init_seed=100，实际batch16、累积1，AdamW lr1e-4、weight_decay0.01、poly0.9、100epochs、AMP初始scale1024、clip1；主任务有效像素CE，验证mIoU选模 |
| 执行 | 原innovation入口；1epoch预检后正式100epochs从头训练；严格配置/源码/数据校验；当前正式串行训练结束前不写入主源码 |
| 输出 | 四尺度融合特征接公共FPN64，输出7类、输入原分辨率；WHU512影像按4块256无重叠拼接；整个评估集混淆矩阵计算mIoU/mF1/Kappa/OA；融合GFLOPs包括必要适配层与创新额外分支 |

三种方法的公共配置与REF-Net、MCANet、WHFNet逐项比对。结构专用参数不要求相同。

## MFNet：本次明确采用 MMAdapter 分支

论文：[A Unified Framework With Multimodal Fine-Tuning for Remote Sensing Semantic Segmentation](https://doi.org/10.1109/TGRS.2025.3585238)。
官方代码：sstary/SSRS，锁定commit `6aabefdd4123842afc822463e0b8be3965e39b6c`。

论文提出两种互斥的多模态微调分支：MMAdapter与MMLoRA。两者都让模态专属低维更新通过两个可学习标量交换信息；MFNet还包括双分支金字塔与四尺度SE融合的DFM。论文明确指出SE本身是采用的已有组件，主要收益来自多模态微调机制。

### 本次实现

`foundation.MFInnovation`、`foundation.MMAdapterBridge`：

1. 保留源码的Img/DSM两个模态内Adapter，以及两个无残差的跨模态MLP Adapter；瓶颈比例0.25。
2. 保留两个初值0.5的可训练lambda，执行双向的自身/对方Adapter更新加权；不加额外sigmoid或clamp。两路更新同时计算，不把已更新的一路错误地再次用于另一路。
3. 在每对R18 BasicBlock之后插入，8个位置；更新的双流特征继续进入后续编码器，保留反馈交互。
4. 保留完整DFM的两组学习型金字塔：转置卷积放大4倍/2倍、Identity、MaxPool缩小2倍；保留光学分支Norm2d、SAR分支BN及GELU的源码区别。
5. 四个源码256通道SEFusion分别融合两模态，最后1×1映射到公共四尺度接口。

### 必要改动和不能声称保留的内容

- SAM的共享冻结ViT与预训练表征改为公共的双独立、全量训练R18，原PEFT结论不适用。
- SAM内部attention/MLP子层位置改为CNN块边界；保留Adapter算子与交互公式，不能称为原SAM块内精确复现。
- 用最深R18特征512→256投影、双线性放大到stride16，满足原DFM单尺度输入要求；这是兼容层，额外计算计入融合GFLOPs。
- 原UNetFormer decoder换成公共FPN64。
- 本ID为MMAdapter，不叠加另一个互斥的MMLoRA变体，也不把DFM单独冒称为MFNet全部创新。
- 源码Adapter用GELU，论文显示公式用ReLU；本次跟随锁定源码GELU，并披露此差异。

## MoBaNet：审查并复用现有机制适配

论文：[Parameter-Efficient Modality-Balanced Symmetric Fusion for Multimodal Remote Sensing Semantic Segmentation](https://arxiv.org/html/2603.17705v1)。
官方代码：sauryeo/MoBaNet，commit `77b59b9ff2763ddc8d07065bb7547f23d292d391`。

`special.MoBaInnovation`已存在，本次不另建一个同名实现。

- CPIA：阶段前投影、两模态拼接生成共享提示、TFT仿射变换；通过源码`Adapter(prompt_add=True)`在瓶颈内注入提示。使用论文Eq5–11组合，区别于部分发布DINOv2路径的直接提示相加。
- DGFM：阶段后两路降维、绝对差、差分门控、对两路原特征加权融合，使用锁定源码。
- MCRM：训练时局部单模态遮挡及主分支错分像素上的两路辅助CE，系数0.01；忽略255。
- 实际B16时使用原CLI比例0.25，即4个样本被选中，其中RGB遮挡2个、SAR遮挡2个，另外12个两模态完整。

必要改动：共享冻结VFM换成双独立R18；四个前阶段提示宽度64/64/128/256，四个后阶段门控宽度64/128/256/512；原两个专用辅助头改为对两路特征调用同一公共FPN64。保留难像素目标，但辅助头结构与原模型不同。原参数高效训练和共享VFM语义不保留。

## M²-DINO：H-M3E、CSDF、GLM、TASC

文献表DOI：`10.1109/JSTARS.2026.3738918`。
官方代码：[hebi2000/M2-DINO](https://github.com/hebi2000/M2-DINO)，commit `8ee624e1cfac4ce4fdb8f592a3fb40b1bb60f0bc`。

现已核对用户提供的论文全文。当前版本为 `PAPER_SPATIAL_GLM_V1`：保留锁定作者源码，并在项目内补齐论文与源码不同的空间专家和 GLM。

### 保留与按论文补齐的机制

- 六个H-M3E：光学条件路由，三专家softmax稠密计算；光学/辅助低秩专家、空洞深度卷积空间专家；rank32；输出端零初始化；残差回注光学流。
- 完整CSDF：通道注意力、分解空间注意力、密集空洞6/12/18分支、可学习softmax加权和残差。
- 原SAR辅助结构专家，包括多尺度/通道细化与stride4浅层结构特征；原深层光学/辅助拼接融合。
- 两个论文版GLM：横向投影后及top-down输入各自GN+ReLU；拼接经Conv3×3→GN→ReLU→Conv1×1→Sigmoid，生成两个独立门控；不是二选一或top-k。
- TASC：stride4辅助结构经过投影和可学习sigmoid门控，加入最高分辨率融合特征；不是显式拓扑运算或拓扑损失。

### 必要改动

1. 冻结DINOv3/SAT-493M改为公共R18；不加载额外基础模型权重，不能沿用原DINO/PEFT效果与效率结论。
2. 原ViT第5/11/17/20/22/23块后的位置映射到R18第2/4/6/7/8/8块后；最后两次顺序执行，六个模块均保留。宽度变为64/128/256/512/512/512。
3. 原固定stride16原始SAR token投影改为各尺度SAR主干特征的1×1+LayerNorm投影；没有CLS/register token。
4. 保留原从零训练的轻量SAR结构分支；它属于创新附加计算，计入融合GFLOPs，不是额外预训练模型。
5. 辅助深层1024特征投影到512，融合后内部256通道；原四个同分辨率ViT tap的人工采样改用R18自然四尺度。GLM与TASC仍位于公共FPN之前，最后投影恢复公共接口。
6. 原普通CE+Dice+SobelBoundary目标统一为公共CE；Dice/Boundary不是模块运行必需的专属融合损失。保留的是融合机制，不是原论文完整训练协议。
7. 源码AuxiliaryExpert的out_gate输出被原完整模型忽略。本适配保留其实际前向计算并计数，只冻结没有损失路径的该小分支参数；其他所需模块均可训练。

## 保留程度的结论

三种方法均不应标为“原论文完整模型创新全部无改动保留”。保留的算子、改变的位置、替换的宿主和未沿用的基础模型/训练政策分别列出：

| 方法 | 主要融合机制 | 仍有实质差异 |
|---|---|---|
| MFNet-MMAdapter | 模态内Adapter、lambda双向交互反馈、完整双金字塔DFM与四SE融合 | SAM子层改为R18块边界、共享冻结主干被替换、选择MMAdapter而非MMLoRA |
| MoBaNet | CPIA、DGFM、MCRM与hard-pixel辅助目标 | VFM/阶段宽度被替换、辅助头改为同一公共FPN |
| M²-DINO | 六H-M3E、三专家稠密路由、CSDF、两GLM、TASC与结构分支 | DINO特征/插入深度/几何与最终decoder被替换，普通Dice/Boundary未沿用 |

方法ID：`mfnet_r18_fpn64`、`mobanet_r18_fpn64`、`m2dino_r18_fpn64`。
配置文件：`configs/innovation/resnet18/whu/full/<method>_seed100.yaml`。

开发阶段先在隔离目录完成CPU验证。按用户要求，正在运行的串行实验全部完成后，受控接入脚本才允许进行GPU AMP检查与主目录安装。实际接入状态以开发报告目录的`installed.json`为准。


## M²-DINO 论文结构修订 PAPER_SPATIAL_GLM_V1

- 空间专家（论文第5页 III-B2）：原源码单 dilation=2 改为 dilation=1/3/5 三个并行深度卷积，由独立的内部路由稠密加权；外层光学条件三专家路由仍保留。下投影/上投影及上投影零初始化保留。
- GLM（第6页式4–6）：两路GN+ReLU后参与门控和加权；门控恢复Conv3×3→GN→ReLU→Conv1×1→Sigmoid，保留两个不互补的独立门控。
- 论文未规定内部路由MLP层宽、GN分组数和门控隐藏宽度。本实现明确选择逐位置rank→rank/4→3的ReLU MLP＋Softmax、GN8组、门控隐藏256；不能声称这些细节来自作者代码。
- 只修订上述两项；六注入点的R18映射、SAR特征token来源、公共CE、FPN64及WHU/seed100/batch16公共超参均沿用。其他已披露迁移差异依然存在。
- 新配置明确标记fusion_variant。旧源码版配置拒绝静默重用；旧检查点、日志和GFLOPs报告保留，新版须重新预检、训练与计数。
- 作者third_party源码与固定SHA均不修改；新增算子通过原融合域计数器自动统计，必须unsupported_count=0。
