# ASD：统一框架下的机制适配说明

本次仅保留 asd_r18_fpn64；CFNet因未找到可核实的对应公开模型代码，已按用户要求移除。DDHRNet、CATNet、DCIFNet的待接入实现继续保留；DDRNet、BEDSN保持删除。评价的是机制迁移，不是原整网复现或原论文性能排名。

## 五层协议

| 层级 | 统一条件 | 本次方法专属内容 |
|---|---|---|
| 输入 | WHU为RGB3+SAR1七类，Potsdam为RGB3+nDSM1六类；256训练裁剪、配对翻转、相同场景划分、归一化、标签映射和基础增强随机政策 | 不额外复制辅助模态通道、不额外引入基础模型 |
| 模型 | 双独立标准ImageNet ResNet18，权重SHA一致；辅助首卷积由RGB权重求和；四尺度64/128/256/512、步长4/8/16/32；同一FPN64 | ASD循环核及通道shuffle；必要的五转四读出适配 |
| 训练 | 实际batch16、累积1、seed=init_seed100、100epochs、AdamW1e-4、wd0.01、poly0.9按成功更新、clip1、AMP初始scale1024、主CE按有效像素 | ASD保留SDA，系数1 |
| 执行 | tools/innovation_benchmark.py入口；配置/源码/数据锁；相同随机与恢复政策；新配方PILOT_REQUIRED | ASD的MMD距离与核计算使用FP32，不能因统一主CE删除；CUDA/AMP检查等待原实验释放资源 |
| 输出 | 四尺度进入原FPN64；原分辨率主预测；512按四块256无重叠拼接；验证mIoU选模，完整评估集混淆矩阵mIoU/mF1/Kappa/OA | SDA仅训练计算，推理无额外对齐分支 |

标准配置目录：configs/innovation/resnet18/{whu,potsdam}/full。ASD两份seed100配置。与对应数据集Concat公共键逐项比较，除方法/variant/状态外一致。Potsdam的sar字段只是历史兼容名称，实际输入nDSM。

## ASD：作者核心源码及论文边界

论文：Aligning semantic distribution in fusing optical and SAR images for land use classification，ISPRS JPRS199:272–288，2023，DOI10.1016/j.isprsjprs.2023.04.008。

作者仓库 https://github.com/Margin1996/ASD ，锁定0466541ec7bc2993859cbc58b28432c6123e1290。sacm.py、sdm.py、README、LICENSE、network.png均保留原始字节并以SHA256校验。论文方法3.1–3.3及公开作者架构图已核对；仓库仅发布核心模块，不是完整训练工程。

### 保留的计算

- SACM：两路独立预BN；全高度/全宽深度卷积；以自身特征循环拼接实现周期边界；两路拼接后groups2 channel shuffle，再分成两路；第二组正交循环卷积；各路残差相加，再把两路相加。
- CRM：作者GAP→1×1降维16倍→BN→Hardswish→1×1→BN→Hardsigmoid，最终是z+CRM(z)。没有改成普通独立SE相加。
- SDA：两模态最高层特征进入作者三高斯核biased MMD；kernel_mul2、kernel_num3；带宽由完整pairwise距离估计并detach，保留包括对角项的XX/YY/XY/YX均值。Eq7的系数1保留。
- 作者network.png显示五处融合；本版保留prepool stem和四个R18阶段，共五处，均有最终预测路径。输出融合不反馈到双编码器，未擅自新增跨编码阶段反馈。

### 必要适配及未完全保留的条件

1. 原双ResNet101换为公共双ResNet18，通道64/64/128/256/512；256输入的循环核尺寸128/64/32/16/8。核覆盖整条轴，没有改成小核、采样注意力或固定低分辨率近似。
2. 原五级读出需接四级公共头：stem融合stride2通过AvgPool2d(2)对齐stride4，加入C1融合读出；其他C2/C3/C4保持自然尺度。这是显式新增的输出兼容连接，无法保留原五级解码几何。
3. 最高层原始双流特征展平为[B,512*8*8]，每幅图像是一个MMD样本。作者sdm.py要求二维向量，但未发布完整调用方；此vectorization是适配选择，不冒称作者实际训练接口。没有全局平均池化、像素子采样或额外可训练对齐MLP。所谓公共latent空间对应高斯核隐式RKHS映射。
4. 按公共主CE政策省去普通Dice，只保留专属SDA：loss=CE+SDA。故不宣称完整沿用原论文CE+Dice+SDA训练设计。
5. SDA仅训练在FP32局部计算；所有向量完全相同时，原自适应带宽为0，本版返回有梯度路径的零损失，避免0/0。正常正带宽结果及梯度与作者公式一致。
6. sdm.py漏写torch/nn导入，由隔离加载器提供；SACM.gama1/gama2从未被forward读取，删除这两个无路径参数，不删除实际算术。

**结论：作者发布的SACM/CRM和SDA有效运算得到保留；宿主、五转四输出、SDA向量接口和普通Dice有明确变化，因此不是整篇论文全部设计无改动保留。**

## 成本、验证与接入

沿用全评估集混淆矩阵统计，不按图像/批次平均；255忽略、union-positive类别宏平均，数值以fraction输出。只报告标准256/batch1/FP32融合GFLOPs，含所有有效循环核、通道操作、必要输出连接，排除公共R18/FPN。SDA仅训练，推理不计算；训练中的额外MMD工作真实执行，但本次未测训练时延/训练GFLOPs，不把它当作零成本。

为ASD新增Hardsigmoid/Hardswish参考算术规则：分别2E（加3、裁剪选择不计、除6）与3E（再乘输入）；其他已支持算子的定义及历史结果不变。不会把不支持算子静默记0。

独立验证覆盖作者SACM前向/全部梯度、SDA三高斯完整Gram公式/梯度、退化带宽和公共配置；实际B16使用真实train数据作单次更新并检查512验证影像拼接，未评估test、未生成训练检查点，不能当作pilot或精度结果。

实现文件rsbench_innovation/asd.py；配方显式锁定AUTHOR_SACM5_SDA_FLATTEN_V1，防止后续悄悄更换对齐接口或融合位置。

原主目录仍有MambaDiffusion正式训练和源码锁。开发目录为/root/projects/rsfusion-five-20261031；受控安装器等待现有串行实验释放，再进行真实CUDA/AMP batch16检查并接入主目录。reports/five_1031_integration/status.json只有INSTALLED才代表主目录已接入；WAITING_EXISTING_TRAINING不代表安装完成。接入后不会自动启动100epoch训练，新配方仍须新pilot。

来源：
- https://github.com/Margin1996/ASD/tree/0466541ec7bc2993859cbc58b28432c6123e1290
- https://doi.org/10.1016/j.isprsjprs.2023.04.008
- 
