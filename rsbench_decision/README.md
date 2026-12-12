# ResNet18 纯决策融合适配赛道

已接入 `efn` 与 `df_fcn`。两路独立的 torchvision ResNet18 和 FPN64 各自产生类别输出；编码器及解码器之间没有特征相加、拼接、交叉注意力或反馈。复用原工程的初始化规则、数据读取、增强和指标。此赛道与 L3 特征模块赛道分开记结果；两路 FPN 的开销完整计入。

这是 **PIE/WHU 分割适配实现，不是两篇论文原数据、原骨干、原训练流程的完整复现**。公开作者源码按固定提交原样保存于 `third_party_decision/`，文件哈希及许可证保存在 `source_manifest.json`，运行前校验。

## 具体实现

- **EFN**：[论文](https://doi.org/10.3390/rs15061546)，[作者代码](https://github.com/gaopiaoliang/Evidential)，提交 `75767a6d1bc3699acf8cbba49c7ba31c43753680`，MIT。将作者 `Evidence_fusion` 原规则推广到逐像素输出，通过代数消去中间量避免每个像素构造K×K矩阵；与作者代码在非退化区对照输出、损失、梯度。训练采用两路与融合输出的 Reciprocal Loss 之和，**明确修正作者 forward 最后一项重复监督第二路的索引**。保留双精度参考测试；AMP时证据及损失在FP32计算。增加 `1e-4` 证据下限及分母保护，处理原式严格零证据时的0/0。预测为Dirichlet均值的log概率，与作者融合证据argmax一致。
- **DF-FCN**：[论文](https://doi.org/10.1109/TGRS.2026.3676291)，[作者代码](https://github.com/Ayana-Inria/BAS_UAV_satellite_fusion)，提交 `80d251fc6d8d2b265f0dab00df5671d1214f134c`，GPL-3.0（作者README声明only）。从 `pixelwise_prob_fus_EM` 的公式实现 `log p_RGB + log(C p_SAR) - log prior_RGB`，返回归一化log概率。PIE/WHU两路类别相同且已配准，因此默认 `C=I`，逐像素融合。先验仅统计**训练清单原始标签**有效像素，忽略255，每类加1个固定伪计数；不照搬UAV的黑像素无效掩膜。两分支分别用CE监督（两项求和），不额外加融合CE。**不包含原论文卫星RF/UAV网络、多分辨率窗口或EM参数估计，也不包含PGF-FCN**；identity矩阵不声称是学习出来的分类误差关系。
- EFN分割头的Softplus替代原预提取特征后的FC分类器；两路均用当前统一FPN。
- 0类语义按原数据配置处理：PIE的0参与训练与评测；WHU原始0映射255，其余类别按已有配置映射。
- `efn.py` 保留MIT来源归属；`df_fcn.py` 是GPL来源公式的适配，GPL作者源文件及许可证独立保留。不要把DF-FCN来源代码改称MIT。

## 配置与启动

在 `/root/projects/rsfusion-benchmark` 中使用 `.venv/bin/python`。生成配置默认**不启动正式训练**：

```bash
.venv/bin/python tools/prepare_decision_benchmark.py
```

生成 PIE、WHU × 两方法 × 2026/2027/2028 共12份配置，继承各自已审核的100 epoch、batch16、crop256、AMP及训练/验证/测试划分。保留 `persistent_workers=false` 以支持epoch边界续训。PIE六类，WHU七类；不互换归一化或标签。

当前 GPU 有其他实验时不要并行正式训练或计时。驱动共用原V2队列的GPU互斥锁；忙时明确退出，不会抢占或终止旧实验。空闲后启动PIE六个正式作业：

```bash
.venv/bin/python tools/prepare_decision_benchmark.py --datasets pie --execute --device cuda
```

单个作业也可以直接运行；输出目录必须不存在：

```bash
.venv/bin/python tools/decision_benchmark.py --train --device cuda --config configs/decision_resnet18/pie/efn_seed2026.yaml --output runs/pie_decision_resnet18_v1/efn_seed2026
.venv/bin/python tools/decision_benchmark.py --train --device cuda --config configs/decision_resnet18/pie/df_fcn_seed2026.yaml --output runs/pie_decision_resnet18_v1/df_fcn_seed2026
```

每轮记录分项损失、val、用时与训练峰值；只按val选择best.pt，训练结束评估test一次。每轮原子保存last.pt，记录优化器、学习率、AMP scaler、随机状态、源码锁与数据身份。Ctrl+C会完成当前epoch后保存暂停；显式续训：

```bash
.venv/bin/python tools/decision_benchmark.py --train --device cuda --config configs/decision_resnet18/pie/efn_seed2026.yaml --output runs/pie_decision_resnet18_v1/efn_seed2026 --resume runs/pie_decision_resnet18_v1/efn_seed2026/last.pt
```

## CPU功能验证

```bash
CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest tests_decision -q
.venv/bin/python tools/check_decision_readiness.py
.venv/bin/python tools/decision_benchmark.py --train --device cpu --smoke --config configs/decision_resnet18/pie/efn_seed2026.yaml --output runs/my_new_efn_smoke
```

`--smoke` 明确切换为合成数据、随机初始化、32×32、batch2、1epoch，并标记 `SYNTHETIC_ONLY`；不能作为论文精度/效率结果。真实样本检查只取训练样本，随机初始化，DF-FCN只用测试用均匀先验，**不将该先验写入正式配置**。没有对测试标签调参。

## 效率

训练完成且GPU空闲后，独立测量：

```bash
.venv/bin/python tools/decision_benchmark.py --efficiency --device cuda --config configs/decision_resnet18/pie/efn_seed2026.yaml --checkpoint runs/pie_decision_resnet18_v1/efn_seed2026/best.pt --output runs/pie_decision_resnet18_v1/efn_seed2026/efficiency_fp32.json --size 256 --batch 1 --warmup 20 --repeats 100
```

FP32端到端包含两路编码器、两路FPN与融合，不含文件读取/H2D。另记缓存分支输出后的decision_only耗时，不把它冒充整网FPS；峰值显存沿用原benchmark的allocated/incremental口径，FLOPs为profiler支持算子的部分估计。`--amp`另存文件，不能覆盖FP32测量。当前接入验证不测GPU FPS或显存，CUDA/AMP稳定性和batch16容量仍须在空闲GPU验证。
