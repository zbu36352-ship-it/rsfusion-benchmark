# 三种方法的公共框架迁移说明（2026-10-31）

本次保留 DDHRNet、CATNet、DCIFNet；DDRNet和BEDSN已按用户要求移除。评价对象为融合/特征交互机制迁移到双独立 ResNet18 + FPN64 后的表现，不是论文原生整网复现。

## 来源及文献表定位

用户工作簿 E:/科研tools/遥感多模态融合方法文献对照表_1031.xlsx 中对应 ID **11、13、15**（首张表第34–38行），DDRNet（ID12）和BEDSN（ID14）不再纳入。“官方代码”列显示文本错位，单元格超链接目标与论文实际仓库对应。本次没有改动工作簿。

| 方法 | 作者仓库 | 锁定提交 | 模型文件 |
|---|---|---|---|
| DDHRNet | XD-MG/DDHRNet | 9105aa6c8a78b296bf6d27f24901f3d5970d92c7（历史提交） | DDHRNet_Code/models/modeling/ddhrnet.py |
| CATNet | ROC-Star/CATNet | 62a77cc1597900d5b235fe81581585e6278edf84 | models/CatNet.py |
| DCIFNet | XD-MG/DCIFNet | 69265ea436afcf8c80069dc9c79e8ab14f5f11e0 | fusion_utils.py + dual_segformerv2.py |

DDHRNet 当前 HEAD3761b689...仅有 README，模型源文件从作者历史提交恢复；其中保存的 README 来自当前 HEAD，不冒充历史提交原文。其余算子及配置均有原始字节 SHA256 清单。原始源码保存在 third_party_innovation/five_1031，使用前校验。没有加载原作者的额外预训练编码器。公共宿主/公共头初始化保持原框架；Paddle/TF迁移模块也从头训练，不声称复现作者跨框架随机状态。读取了核心源码、前向连接和发布训练脚本；本次未取得三篇论文全文逐公式核对，因此下文的“保留”首先指锁定发布代码的机制，不能扩大成论文全文全部创新已核验。

## 五层公共协议

协议 INNOVATION_R18_FPN64_HOSTWIDTH_CSE_V2。所有新增配置复制对应数据集的 Concat seed100 公共条件，仅改变 method、适配状态和预检状态。

| 层 | 公共条件 | 允许的专属路径 |
|---|---|---|
| 输入 | RGB3 + 辅助1通道，严格配准，256训练裁剪、同步水平/垂直翻转、原划分/标签/归一化；按seed/epoch/index固定基础增强 | CATNet边缘机制使用标签派生边界，仅训练时供损失使用，推理无标签依赖 |
| 模型 | 独立标准双R18、ImageNet同SHA、SAR/辅助首卷积权重通道求和、原BasicBlock不改；64/128/256/512、stride4/8/16/32；同一FPN64 | 保留专属反馈、虚拟高分辨率状态、跨尺度特征递推、边缘特征、必要投影 |
| 训练 | seed=init_seed100、实际batch16、累积1、100epochs、AdamW1e-4、wd0.01、poly0.9按成功更新、clip1、AMP初始scale1024；主CE按有效像素 | CATNet first-cascade辅助CE与边缘BCE各1 |
| 执行 | tools/innovation_benchmark.py统一入口；源/数据/配置锁；epoch边界恢复；沿用成功更新与AMP策略；新增配方PILOT_REQUIRED | 尚未完成CUDA/AMP预检不得宣称GPU batch16就绪；不启动100epoch正式实验 |
| 输出 | 四尺度进入同一FPN64；原分辨率预测，256非重叠拼接512评估；验证mIoU选模 | 训练允许边缘辅助预测和共用FPN64的first-cascade预测，最终推理只有一个主输出 |

WHU为RGB+SAR七类（原0/255忽略，1..7映射0..6）；Potsdam为RGB+nDSM六类（0..5、255忽略），sar字段在Potsdam中是兼容字段名，不改变传感器语义。

## DDHRNet：跨模态 MSE 与逐阶段多分辨率融合

来源 DOI10.1016/j.jag.2022.102896。原方法在双HRNet阶段2、3、4的2/3/4条并行分支上融合，总计9个MSE。

源码MSE为：x=concat(opt,sar)，w=sigmoid(FC(ReLU(FC(GAP(x)))))，opt_out=opt+Conv1x1(x*w)。两FC宽度都是2C（reduction_ratio=1）；不是两路独立SE后相加。SAR不接收融合回写。

适配：R18取得C1/C2后执行2个MSE；C2更新后进入光学C3，再对保留的C1/C2及新增C3执行3个MSE；更新C3进入光学C4，最后执行4个MSE。SAR各阶段独立推进；浅层光学bank保留到最终读出。9个MSE及单向反馈均有预测路径。

保留：MSE全部算子、2/3/4逻辑分支数、光学残差反馈和四级融合读出。
改变：HRNet持续并行卷积及分辨率交换由顺序R18和保留特征bank替代；原HRNet高分辨率表征、原阶段几何、通道40/80/160/320不保留。**不能声称整个DDHRNet核心架构完全保留**，可称9-MSE及反馈机制迁移。

## CATNet：CMFM、AFEM、两级级联与边缘注入

来源 DOI10.1109/TMM.2023.3294003，原RGB-D二值显著目标检测。

保留：两流最高层复用同一个AFEM（1×1、dilation2/4/6、各空间注意力、全局池化分支）；四级CMFM分别通过乘积空间权重与通道权重重标定，再concat(乘积,相加)；两级MSFA/AFF自顶向下级联；第一级输出在第二级所有尺度重新注入；Depth侧浅层边缘模块、RCAB及边缘特征与语义特征连接。没有仅抽出CMFM就声称保留CATNet。

适配：Swin宽度128/256/512/1024变为R18的64/128/256/512；CMFM输出为双倍宽度，级联按128/256/512/1024执行，最终投影恢复公共接口。原第二级12/24/48固定网格按实际尺寸改写。原末端二值分类头由公共FPN64替代；first-cascade训练预测也复用同一FPN对象，不新增分割头。

保留训练依赖：主CE + first-cascade辅助CE + 边缘BCE，后二者系数各1。边缘特征推理仍计算并参与最终输出；边缘训练头仅训练执行。原二值mask的Canny30/100目标改为多类标签四邻域边界，忽略void及其相邻像素，明确属于任务适配而非原论文边界协议。

删除：发布代码中从未执行的CMFM.ca、DFEM.depth_spatial_attention、RFEM.rgb_spatial_attention声明；不是剪除有效计算。完整特征机制保留，主干、几何、任务和监督头改变，**不能称为原系统无改动复现**。

## DCIFNet：DF-CEM → 并行PAIM → 三个EFM

来源 DOI10.1109/TGRS.2025.3609898。采用实际DCIFNet工厂所调用dual_segformerv2.py中use_fdem=True、use_tsam=True分支；不是同仓库未正确实例化TSAM的旧dual_segformer.py。

保留：逐阶段LN后，双向signed difference→GAP/GMP→1×1→MLP/Sigmoid权重；对方特征加权注入并保留自身残差，更新后进入下一阶段；PAIM并行通道与空间路径；每模态一个EFM合并通道/空间输出，再一个EFM融合两模态。四尺度全部进入公共FPN。

Paddle算子经过局部AST框架语法转换：Layer/Conv2D/transpose/axis/concat/max等转换为等价PyTorch接口；不导入Paddle训练入口，不改原始third_party字节。原MiT64/128/320/512变为公共64/128/256/512，LN epsilon1e-6。

当前变体：`PAPER_PAIM_SIGMOID_CHANNEL_SPLIT_V1`（2026-11-14）。PAIM按论文§III-C式(10)–(15)修正：

- 通道与空间权重均采用独立Sigmoid，替换发布代码的末维Softmax。原通道Softmax因末维长度1而恒为1，原空间Softmax沿宽度归一化，均不符合论文这两处公式。
- 通道权重保持[B,2C,1,1]并沿通道chunk成两份；空间权重保持[B,2,H,W]并沿通道chunk成两张图。避免直接reshape[2,B,C,1,1]在B>1时错配样本与模态。
- 修正在本地适配类`DCIFPaperChannelAttention/DCIFPaperSpatialAttention`完成，保留原MLP卷积参数、名称与初始化，不修改锁定third_party字节；通用PaddlePort保持原语法转换规则。
- DF-CEM、三个学习型EFM、四尺度反馈、双R18及公共FPN/训练配方保持当前Benchmark定义。这是论文PAIM修正版的机制迁移，不是原双SegFormer-B5整网复现。
- 未调用的ChannelEmbed、conv_after_fusion、lrelu仍不实例化。测试按独立公式核对前向、全部输入/参数梯度，并覆盖B=1/2/16的逐样本和批次置换一致性。

历史Softmax版本的结果、receipt与checkpoint不代表此变体。正式结果须重新训练并重新测量复杂度/速度；即使state_dict形状相同，也不能将旧权重视作修正版已训练权重。正常训练/续训入口的源码锁随代码变化，不伪造或更新历史receipt来绕过身份检查。

## 指标、参数和计算成本

沿用全评估集混淆矩阵口径：mIoU/mF1为union-positive类别宏平均，OA按全像素，Kappa保留负值，退化pe=1为null；255忽略。没有按图像平均，也不去除仅误预测出现的类。

参数分backbone、fusion_and_interfaces、common_fpn64计数，训练专属边缘头计入总/可训练参数。推理GFLOPs_fusion含必要投影、反馈、内部跨尺度/边缘特征和上下文，排除两个公共编码器、公共FPN及训练专属监督算术；FMA=2，标准256、batch1、FP32，未知算子必须为0，否则报告失败。CPU边界目标生成与训练辅助FPN调用是额外训练工作，不会被虚报为推理FLOPs；本次没有测训练时延或AMP推理时延。

## 验证和接入状态

reports/five_1031/*_check.json：真实训练数据的实际B16单次前后向/AdamW更新、非零边缘梯度、512验证影像拼接形状；*_gflops.json：完整算子账本。只读取验证影像检查形状，不计算验证排名；不评估测试集，不生成训练检查点，不算pilot完成。测试覆盖公共宿主/公共头初始化、历史源码保持、指标、成本及新增机制公式/梯度。

**开发目录** /root/projects/rsfusion-five-20261031。原/root/projects/rsfusion-benchmark内MambaDiffusion正式训练仍使用源码锁，不能在其训练/计数/最终profile期间改写注册与源码。完成隔离验证后，由受控安装器等待现有串行任务释放，再执行CUDA/AMP真实B16检查并安装。具体状态看原项目reports/five_1031_integration/status.json；只有INSTALLED表示主目录已接入。WAITING_EXISTING_TRAINING、GPU_CHECK_FAILED或SOURCE_CHANGED均不表示完成。旧pilot/receipt不改写；新图需新pilot。

新增方法ID：ddhrnet_r18_fpn64、catnet_r18_fpn64、dcifnet_r18_fpn64。
新增配置位置：configs/innovation/resnet18/{whu,potsdam}/full/<method>_seed100.yaml。所有新配方均需要预检，不会因单步检查而自动放行正式训练。
