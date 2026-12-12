# 三种频域融合方法：公共框架适配说明（2026-11-02）

本实现用于比较论文融合机制迁移到公共实验框架后的效果及成本，不是原论文整网复现。
当前实现首先在 /root/projects/rsfusion-frequency-20261102 验证；主目录有正式串行训练时，不能改变其源码锁。安装助手等待原有任务和实验锁释放，执行六组真实 CUDA/AMP batch16 检查后才安装到 /root/projects/rsfusion-benchmark。
安装助手只验证和安装，不启动正式训练。状态见主目录 reports/frequency_1102_integration/status.json。

## 五层公共条件

| 层级 | 实际执行规则 |
|---|---|
| 输入 | 对齐 RGB3+辅助1、256×256；WHU RGB+SAR七类；Potsdam RGB+nDSM六类，辅助字段仍名 sar；沿用现有划分、标签映射、归一化、按 seed/epoch/index 固定的配对裁剪和翻转。 |
| 模型 | 独立双标准 ResNet18，固定 SHA256 的 ImageNet 权重；单通道首卷积由 RGB 权重求和；输出接口64/128/256/512，步长4/8/16/32；最终统一同类、同初始化策略 FPN64。必要内部投影和机制特征解码器计入 fusion。 |
| 训练 | seed/init_seed100；实际 batch16、累积1、100epochs、AdamW、lr1e-4、wd0.01、poly0.9、clip1、AMP初始scale1024。主任务为有效像素 CE；保留下述方法专属目标；一轮 pilot 后才能锁定100轮配方。 |
| 执行 | 公共 innovation_benchmark.py 入口、相同顺序和恢复协议；FFT/db3等局部FP32见下文；其余遵循公共AMP。源码/配置/数据/环境锁与epoch边界恢复沿用。 |
| 输出 | 四尺度机制特征送统一FPN64，输出原输入大小像素预测；验证 mIoU 选模，完整训练后测test；256非重叠拼接完整512影像；全评估集一个混淆矩阵，忽略255；mIoU/mF1/OA/Kappa输出小数，假阳性独占类别计入宏平均。 |

## FDMF-Net

来源：https://github.com/fy-sun/FDMF-Net ，提交15c5aa2898d6b8636aedd8dc997f446c47030f12。2026-11-14当前变体：`HARD_RECT_FFT_STE_BOUNDARY_MI_V2`。

保留8个FFT分解、8个频率—空间增强及增强状态反馈、4个低频自注意力、8个低频到高频交叉注意力；内部64/128/320/512维和1/2/5/8头，C3保留256<->320接口。最深层保留两个CLUB及learning_loss、一个MINE，目标为CE+.01*CLUB合计−.05*MINE。FFT/MI为局部FP32，注意力query256精确分块。

`STEFrequencyModule`修复发布硬索引的梯度断路：前向仍使用源码round/int及半开切片二值矩形；训练反向通过`hard+(soft-soft.detach())`回到rate_conv和alpha_h/w。soft为上下/左右四个sigmoid边缘的可分离矩形，连续半径来自原阈值预测，边缘偏移0.5频率格、温度固定1格。未增加alpha重参数化或半径clamp。推理及no_grad不构建soft代理。该STE是本地适配修复，不是论文/作者给出的反向公式；third_party字节未变。

不新增可训练参数，保留参数名称/形状/初始化。8组共32个边界参数张量已可学习，不再豁免无梯度。末级两个spatial_gate仍无后继消费者，保留其原始无梯度记录，本修复不扩大到该路径。

测试验证训练/推理与作者硬掩码前向逐值一致，并将反向与独立平滑矩形梯度对照；不能用硬函数数值差分验证故意采用的STE。GPU完整B2/256模型的FP32及公共loss-scaled AMP下，32个边界参数张量均有有限非零梯度并实际更新。当前三份配置显式更新variant，旧标识被拒绝。历史精度/权重/receipt不改写，新训练与新指标必须匹配此变体。

推理不计算soft代理；新增代理与反向属于训练成本，不混入推理融合GFLOPs。原MI前向及attention重算账本仍按原归属记录，它们不代表新增STE在内的完整训练总成本。

## MSFFNet

来源：https://github.com/yhhhw/Multimodal-segmentation-network ，提交828e102c8648e14700d7ab91405be2c2a976b41d。
论文：https://www.mdpi.com/2072-4292/17/22/3745 。变体 AUTHOR_DB3_HBFM_MSCAM_V1。

保留四尺度HBFM：RGB用ConvNeXt式空间卷积（深度1/1/3/1）；辅助模态保留WTM，包括空间嵌入、正弦位置编码、db3/zero小波分解、四个9×9子带深度卷积、逆db3、三次串行token池化和门控channel mixer。随后保留拼接投影与残差精炼，以及全部四个MSCAM空间多尺度条带卷积/通道注意力。
ResNet50换为公共R18，通道256/512/1024/2048改为64/128/256/512。内部Spatial_embedding的4096/1024/256/64保持256输入的原值。源码kernel_size、num_groups、num_heads和sr_ratio中未实际使用的声明不虚构为执行模块。
消除硬编码cuda0，按输入device分配；db3分析、子带卷积、逆变换局部FP32，返回输入dtype，其余遵循公共AMP。采用pytorch_wavelets1.3.0，变换公式及边界模式不改。移除源码从未执行的DWT.conv_cat、WAM.layer_norm，和被覆盖的MSCAM BatchNorm。原FPN换公共FPN64，公共CE，无新增专属监督。

重要源码边界：WTM实际先展平输入为[B,C,HW]，再unsqueeze为[B,1,C,HW]做DWT；不是在每通道原始H×W网格直接做小波，最后也是源码原样reshape回去。本适配保留这种token排列；不能把代码结果解释成已经验证论文每条空间公式。原RGB+DSM机制用于WHU时第二模态变为SAR，物理意义改变。

## AFF-Net

来源：https://github.com/lanmao-create/AFF-Net ，提交049414e7c40c9597e93baa45cc3716b41585a275。2026-11-14当前变体：`FDF_SDA_LEARNED_VIS_HAAR_L1_V2`。仍选择发布文件后定义的FTUNetFormerV2 frequency/stage2特征路径，third_party字节保持锁定。

四尺度FDF、两处SDA和完整256维特征解码链保留；四状态投影到公共FPN64。原图Haar细节仍供SDA使用。α参数初始0.3后Sigmoid，非固定0.3。

旧固定输入DWT->IDWT的0.1 MSE诊断项移除。当前train路径在SDA后x1上新增1x1 Conv256->12，插值至输入半分辨率，分为RGB LL/LH/HL/HH，单级Haar IDWT生成VIS预测。输入由真实配置mean/std反标准化为单位强度目标，不额外clip；以RGB通道L1求和、BHW像素均值计算0.1 Lrecon。该项真实依赖融合与SDA参数。论文式17支持VIS L1目标，但未给出可学习头结构或当前0.1系数；此头、子带层级/插值和权重为明确本地补建设计，不称作者原实现。

新增3084个训练专用注册融合参数。eval不执行重建头、额外IDWT或损失，注册参数计数与推理激活参数须区分；训练计算不混入推理GFLOPs。重建预测/IDWT/L1在FP32执行，分割沿公共AMP。模型构造自动从当前配置传入RGB mean/std，不把网络标准化值直接当原图强度。

单独重建损失反传（不含CE）已验证四个FDF和1/8、1/4两处SDA gate/align/fusion卷积有非零有限梯度；独立L1归约、反标准化、eval零调用及保留特征链对照测试通过。GPU完整B2/256在FP32和loss-scaled AMP下通过，重建头实际更新，推理计数无未覆盖算子。旧AUTHOR_FDFV2_SDA_DECODER256_V1配置被拒绝，三份配置改为当前variant。历史receipt/权重/指标不重标，新训练目标需新训练。

门控BN/Conv顺序和原图细节J4是沿用的发布行为，本次修复不改这些独立纸码差异。SDA本身是门控细节残差注入，并不要求额外预测残差目标。

## 计算成本与验证

GFLOPs_fusion沿用FMA=2、batch1、256、FP32数学工作量；主干和公共头不计入该列；频域分支、必要投影及AFF特征解码链全部纳入。FFT为声明的理论估算；pytorch_wavelets算术可在ATen层看到，按真实卷积/转置卷积运算计数。MSFF的12处AvgPool1d、AFF的eval原地dropout，以及FDMF训练MI的logsumexp已补齐公开公式；未知算子仍严格报错。训练MI前向、AFF学习型重建及注意力重计算按训练路径区分，不混淆推理GFLOPs；反向、优化器和硬件实测训练成本不能由该列代表。全模型时延仍按公共batch1/预热20/100次记录。

工具 tools/verify_frequency_1102.py：读取真实train前16样本，一次AdamW更新；输出和梯度有限检查；仅FDMF明确的源码无梯度参数可豁免；再检验val第一张完整影像拼接与GFLOPs覆盖。它不构成pilot，不评价test，也不提供准确率结论。六组CPU结果见 reports/frequency_1102；CUDA/AMP六组需等待正式训练释放GPU。
测试 tests_innovation/test_frequency_1102.py 包含密集注意力值/梯度对照、db3原实现值/梯度对照、FDMF反馈及MI梯度、AFF完整特征链/小波门控对照、配置与新增成本公式检查。

正式训练示例（安装状态为INSTALLED后，在主目录运行；先pilot再锁定全程，沿用公共入口要求）：
` .venv/bin/python -B tools/innovation_benchmark.py --check --device cuda --real-batch --backward --config configs/innovation/resnet18/whu/full/fdmfnet_r18_fpn64_seed100.yaml `
其余方法名msffnet、affnet；数据集目录potsdam对应六类。主目录尚未安装时请勿把隔离实现当成已注册方法。
