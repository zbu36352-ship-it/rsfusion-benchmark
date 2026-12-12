# Sigma：公共双 ResNet18 / FPN64 的融合与通道感知解码迁移

核查日期：2026-10-31。本次新增的是 Sigma 这一篇；用户末尾沿用的“4篇”模板不改变本次指定方法。

论文：[Sigma: Siamese Mamba Network for Multi-Modal Semantic Segmentation](https://arxiv.org/abs/2404.04256)，WACV2025。核对作者仓库 [zifuwan/Sigma](https://github.com/zifuwan/Sigma)，固定commit `98ba3c6938d29169bbd27f91519084bb462561df`；原文件与逐文件SHA256位于 `third_party_innovation/sigma/manifest.json`，模块导入前逐项核验。使用API固定commit下载源码，未把临时分支HEAD当成稳定证据。

实现：`rsbench_innovation/sigma.py`；CPU等价递推检查：`sigma_scan.py`；方法ID：`sigma_r18_fpn64`；强制variant：`AUTHOR_CROMB_CONMB_CVSS12_R18_V1`。

## 关键结论

**四尺度CroMB→ConMB融合、完整双向拼接扫描、通道注意力，以及原三层递推解码的12个CAVSSB均保留。原共享VMamba孪生编码器没有保留，因此不能写成“Sigma的所有关键创新完整复现”。**

当前定位是融合机制迁入公共框架后的表现与计算成本，不能直接对照原论文整网精度、轻量化结论或参数排名。

## 五层基准

| 层级 | 公共规则 | Sigma 的必要差异 |
|---|---|---|
| 输入 | 空间对齐RGB3＋辅助1；256×256；沿用原清单、标签映射、归一化和确定性基础增强 | 原论文RGB+热红外/深度，迁移为WHU RGB+SAR、Potsdam RGB+nDSM；不凭空补通道，不改变公共归一化。 |
| 模型 | 两条独立标准R18；原固定ImageNet权重，辅助首卷积RGB权重求和；四尺度64/128/256/512、步长4/8/16/32；同FPN64 | 保留融合及创新解码模块。原共享VMamba被独立R18替换；原96/192/384/768宽度随公共接口改为64/128/256/512。没有额外VMamba编码器和预训练。 |
| 训练 | 实际batch16、累积1、seed/init_seed100、100epochs、AdamW lr1e-4、wd0.01、poly0.9、clip1、AMP scale1024；CE | 源MambaDecoder分支本来将deep_supervision设为False，没有融合专属附加目标，故不新增损失。融合和创新解码从头初始化。 |
| 执行 | 原入口、数据顺序、AMP、检查、记录和epoch恢复规则 | 保留源码FP32 selective scan；训练对CroMB、ConMB和每个CAVSSB做激活重算，保持随机深度的RNG。CPU仅用等价递推验证，CUDA使用现有隔离环境中的core扫描ABI。 |
| 输出 | 四尺度融合特征送同一FPN64，原输入分辨率分割；WHU7类、Potsdam6类 | 三个递推解码尺度的上采样前状态，加最深融合状态组成公共四尺度；普通全分辨率上采样/分类读出由公共头替代。 |

WHU标签原0/255忽略，1..7映射0..6；Potsdam0..5有效、255忽略。两者分别为RGB+SAR和RGB+nDSM，不能混写成六类RGB+SAR。验证按256不重叠分块拼图，用全评估集累积混淆矩阵计算小数形式mIoU/mF1/OA/Kappa，含仅误预测出现类别；验证mIoU选模，正式训练完成后才评估测试集。

## 论文创新与实际代码路径

### 1. 孪生Mamba编码器

作者 `models/encoders/dual_vmamba.py` 只有一个 `self.vssm`，两模态均调用它，实际共享权重，并由VSS块获取长程依赖。

公共框架要求两条独立标准ResNet18。这一部分不能原样移植：本实现没有共享R18权重，也没有在其BasicBlock中偷换为VSS。二者初始化政策相同但参数独立；R18块的数量、通道与步长均保持公共条件。**孪生权重共享和Mamba主干是明确损失的架构特性，必须披露。**

### 2. Cross Mamba Block / CroMB

原函数 `Cross_Mamba_Attention_SSM.forward` 为两模态分别计算delta、A、B、C，随后让RGB状态用辅助模态的C读出、辅助状态用RGB的C读出；各自保留u、delta、A、B、D。它不是简单的特征加法，也不是QKV注意力替代品。

本实现逐字提取相应源类，保留独立输入投影、源共享depthwise卷积、SiLU、跨C读出、各自LayerNorm、各自输出投影和残差。四尺度各一个CroMB；d_state4、ssm_ratio2、dt_rank=ceil(width/16)、3×3深度卷积。独立测试实际截获扫描实参，证明交换的是C，未同时误换状态输入或动力学矩阵。

### 3. Concat Mamba Block / ConMB

原逻辑先分别投影两路，经过各自depthwise卷积，再将两个模态的空间序列沿序列维拼成长度 **2HW**，扫描正向和完整反向，合并后切回两模态。SE权重来自两路投影后的池化描述子，交叉作用于另一模态扫描结果；拼接通道后输出投影，外层加上两路残差之和。

上述扫描长度、双向性、SE取值位置与交叉方向均保留。**没有把ConMB换成四方向单模态扫描，没有缩短序列、窗口化或重置跨模态边界的状态。** 原源码在获得四尺度编码特征后做融合，不将融合结果送回后续编码块；本实现也不新增这种反馈。

### 4. Channel-Aware Mamba Decoder / CAVSSB

该部分是论文强调的创新，不能只保留CroMB/ConMB后删除。本实现保留源MambaDecoder的有效特征解码路径：

- 最深融合特征先PatchExpand：C4→C3。
- 在C3、C2、C1分别融合该尺度skip，每层4个CVSSDecoderBlock，共12个。
- 每个块保留归一化、4方向SS2D、可学习残差缩放、卷积通道注意力分支；SSM状态维度4、扩展比2。
- 原depths默认[4,4,4,4]，最深层只PatchExpand，实际三组4块；原16项drop_path计划中取[8:12]、[4:8]、[0:4]，本实现同样取值，不擅自减少深度。
- 保留C3/C2组后的源UpsampleExpand（线性降通道、双线性上采样、LayerNorm）及最终C1的norm_up。

公共输出取C3/C2/C1组**上采样前**的中间状态与最深融合状态，以原64/128/256/512顺序送公共FPN64。原FinalUpsample_X4和分类卷积属于普通最终读出，用公共头替代；深监督在作者builder所选分支已关闭，本实现也不新增。

独立检查将公共适配的解码权重拷入源MambaDecoder，直接对照其forward_up_features，确认最终C1特征一致；同时检查12个CVSS块全部调用和四尺度输出尺寸。必要的创新解码叠加公共FPN会增加成本，这部分全部计入，不能称作免费适配。

## 扫描后端、数值与成本

CUDA使用既有 `.mechanism_deps` 中的 `selective_scan_cuda_core`，由源SelectiveScan.forward/backward调用，其u/delta/A/B/C/D/bias/softplus/nrows ABI保持一致。CroMB原先调用另一selective_scan包装接口，本实现统一至同一递推核心；这属于必须披露的执行适配。GPU数值/全梯度对照和实际AMP batch16检查在既有训练释放资源后执行，通过前不宣称GPU已验证。

CPU递推仅为验证提供：每64个位置保存状态，反向按块重算、向前一块传回状态梯度。**64不是截断长度**，状态和梯度跨块连续。独立双精度测试跨131个位置、覆盖分组1/2以及softplus开关，与完整未分块递推核对全部7组输入/参数梯度。生产CUDA不使用这个慢速CPU循环；不能用CPU参考耗时推断论文GPU效率。

融合算量按公共FP32、batch1、256输入、FMA2口径。CroMB、ConMB、全部12块创新解码、PatchExpand/必要上采样计入；双R18和FPN不计入融合GFLOPs。对扫描单独记录递推理论成本，方向/模态拼接的长度均由真实张量提供。必须实际观察 **24次扫描调用＝CroMB8次＋ConMB4次＋CVSS12次**；缺失则拒绝出完整成本。CUDA不透明内核的递推成本标记THEORETICAL_ESTIMATE，不伪称逐指令精确数。

训练激活重算增加额外前向计算，另记录估计，不把一次推理GFLOPs当完整训练成本。完整模型时延仍待空闲GPU按warmup20、repeat100、batch1正式测量，本轮不虚构时延或精度。

## 配方与交付状态

配方：
- `configs/innovation/resnet18/whu/full/sigma_r18_fpn64_seed100.yaml`
- `configs/innovation/resnet18/potsdam/full/sigma_r18_fpn64_seed100.yaml`

真实数据单次检查沿用 `tools/verify_five_1031.py sigma whu cpu` / `sigma potsdam cpu`；结果见 `reports/five_1031/{whu,potsdam}_sigma_check.json` 及对应 `_gflops.json`。每次检查包含16张真实训练裁剪的前向、CE、反向、全部参数有限梯度、裁剪、一次AdamW更新，以及验证影像分块拼图输出；不保存训练检查点，不评估测试集，不给精度结论。

开发副本：`/root/projects/rsfusion-five-20261031`；目标：`/root/projects/rsfusion-benchmark`。既有正式训练源码锁保持不变；当前先完成副本验证，然后扩展原等待安装程序，待训练退出后完成CUDA扫描数值对照、实际AMP16检查，再安装目标目录。状态以目标 `reports/five_1031_integration/status.json` 为准。

## 已核算的规模

融合及必要接口参数为11,750,992；标准256、batch1的融合GFLOPs为9.077824618，含全部24次扫描及12个创新解码块，未覆盖算子为0。此数含扫描递推理论估计，非原论文整网算量。CPU源解码器对照验证和真实数据检查记录保存的执行范围，不能据此写GPU AMP或精度实验已完成。
