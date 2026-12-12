# 遥感跨模态融合模块 Benchmark

当前实现 WHU-OPT-SAR / PIE-RGB-SAR 的监督语义分割主线。分类、检测、多时相和基础模型适配器须建独立赛道，不能把本代码结果宣称为覆盖文献表全部任务。

## 在 VS Code 中使用

WSL2 Ubuntu-24.04 项目：`/root/projects/rsfusion-benchmark`。VS Code 的 WSL 窗口选择“打开文件夹”，打开这个目录；解释器选 `.venv/bin/python`。

```bash
cd /root/projects/rsfusion-benchmark
source .venv/bin/activate
python tools/fetch_sources.py
python -m pytest -q
python run.py --config configs/smoke.yaml --synthetic --method concat --output runs/my_smoke
```

模拟数据只验证代码，不能用于论文精度、训练效率结论。已有运行目录不会被覆盖。

## 模型与方法

双分支 torchvision ResNet-18；光学原始3通道，SAR1通道的首层权重从RGB均值转换；骨干独立参数。统一64通道FPN分割头。默认仅在1/16尺度（stage index 2）替换融合模块；其他尺度全部固定加法，保证解码器输入相同。所有方法的两路骨干与解码器初始权重逐项一致，模块使用同一随机种子策略。

运行名：`rgb`, `sar`, `early_concat`, `add`, `mean`, `concat`, `aff`, `iaff`, `cmx`, `asanet`, `pad`, `late_logits`。

- aff/iaff、CMX(FRM+FFM)、ASANet(SFM+CFM)、PAD 使用作者原始模块类；来源提交和SHA256记录在 third_party/source_manifest.json，原文件保留；许可证的未核实状态明确记录。
- 四份源码现已与指定 commit 的文件逐字节核对；运行时验证 SHA256，禁止静默修改作者代码。
- iAFF作者forward第二次仍调用global_att，注册的global_att2完全不执行。当前保留该注册分支与作者参数量，并另记未使用参数。此前移除分支的 iAFF 检查点与统计不能混入当前正式实验；不宣称已修正为论文理想结构。
- ASANet仅通过AST提取SFM/CFM/MLP原类，ConvModule/build_dropout来自mmcv-lite，不改算法体。
- PAD原始辅助惩罚默认加入训练，按选中尺度求和；FFT部分强制float32，其他操作遵循AMP。必须在结果表注明混合精度策略。
- `feedback:false`是受控的终端特征融合移植实验；CMX/ASANet修正特征不回流后续编码层。`feedback:true`及`fusion_stages:[0,1,2,3]`形成不同的交互/多尺度赛道，禁止与默认单尺度组混在一个排名里。
- `early_concat`使用一个4通道骨干；`late_logits`使用两路骨干和两个同结构头，平均**logits**。这些是完整融合策略基线，总参数量应如实比较，不声称仅融合模块差异。
- 原论文骨干/训练/插入位置不同，本实现统一移植不等于复现原论文。AFF原文非跨传感器遥感，标注“通用迁移基线”。

## 数据应放哪里

建议存放在 Linux ext4，如 `/root/datasets/WHUOPTSAR` 与 `/root/datasets/PIE-RGB-SAR`，不用上传到聊天或外部服务。Windows网盘已下载则下载完成后复制/解压到这些目录，无需重复下载；也可先用 `/mnt/e/...` 跑通，但大量小文件训练优先ext4。

每个集合用CSV，列为 `id,opt,sar,label,scene`；路径可绝对或相对CSV。scene必须是可信的**原始大图/区域ID**，不是裁块ID。工具不会擅自随机划分裁块。

PAD版WHU预期目录 opt / sar / lbl8，作者只有train/test文件。正式实验需从train的原始场景中固定留出验证集，保留test；审查同一原图裁块是否跨集合。若原划分已泄漏，应建立公开可追踪的新空间划分，并说明无法直接对照原论文数字。

PIE论文原训练2433、评估2432，但实际下载版本可能不同；确认下载包名单与标签。原评估集合不要同时用于学习率调参和最终测试。缺少源场景ID时，`strict_scene:false`只允许明确标为UNVERIFIED的探索运行，不能证明空间独立。

```bash
# 仅举例；目录、列表与scene提取规则须对应实际文件
python tools/prepare_manifest.py --opt /root/datasets/WHUOPTSAR/all_512x512/opt --sar /root/datasets/WHUOPTSAR/all_512x512/sar --label /root/datasets/WHUOPTSAR/all_512x512/lbl8 --list /root/datasets/WHUOPTSAR/splits/train.txt --scene-regex '(NH[0-9A-Z]+)_[0-9]+' --output manifests/whu_train.csv
```

分别准备train/val/test，更新configs/whu.yaml或pie.yaml。检查SAR真实通道数（不默默复制灰度SAR成3通道）、TIFF通道顺序、标签编码、数值范围。scale:null和PIE label_map:null故意避免未知数据被错误归一化；数据就绪后设置。读取器支持HWC或单通道TIFF/PNG，不猜CHW或颜色标签映射。归一化统计仅使用训练数据；增强的裁剪/翻转在两模态与标签上严格同步。评估不随机裁剪，WHU可评估完整512块。

`tools/split_train_scenes.py`可从作者TRAIN清单按原始scene留出验证集；`tools/inspect_train.py`检查训练数据的通道、原始标签、范围，并按显式scale统计训练集mean/std。例如核实8bit编码后执行：

```bash
python tools/split_train_scenes.py --input manifests/whu_author_train.csv --train-output manifests/whu_train.csv --val-output manifests/whu_val.csv
python tools/inspect_train.py --manifest manifests/whu_train.csv --opt-scale 255 --sar-scale 255 --output whu_train_stats.json
```

```bash
python tools/audit_data.py --config configs/whu.yaml --output whu_audit.json
python run.py --config configs/whu.yaml --method concat --output runs/whu_concat_seed2026
python tools/sweep.py --config configs/whu.yaml --output runs/whu_main
```

## 公平协议

固定数据版本/划分、通道、裁块、预训练、初始化、任务头、融合尺度、训练步数、有效batch、增强、精度策略。默认batch2、AMP，显存不足时统一降低配置，而非只降低某个方法。训练50轮是启动配置，不是已经验证的最优预算；用共同验证集做等预算学习率搜索，最终每方法至少3种子。骨干默认训练；冻结骨干属于另一个实验。

训练记录配置、来源、清单哈希、环境、每轮耗时/训练峰值显存；只按val选checkpoint，训练结束后一次评估test。指标按全测试集合累计混淆矩阵计算，不平均每张图mIoU；没有并集的类别排除并显示null。PAD辅助损失改变训练目标，结果标注“模块+配套损失”。

启用CUBLAS_WORKSPACE_CONFIG与deterministic_algorithms(warn_only=True)。部分CUDA算子仍可能不确定，日志与环境会记录；不保证逐位可重复，需多种子报告均值与标准差。

## 测效率

```bash
python measure_efficiency.py --config configs/whu.yaml --method concat --size 256 --batch 1 --output concat_fp32.json
python measure_efficiency.py --config configs/whu.yaml --method pad --size 256 --batch 1 --amp --output pad_amp.json
python measure_efficiency.py --config configs/whu.yaml --checkpoint runs/whu_concat_seed2026/best.pt --size 512 --output concat_trained_512.json
```

CUDA事件同步计时，预热后重复100次，报告均值/中位/P95、图像每秒、完整模型参数量、峰值allocated显存与增量；每尺度模块独立测量。输入在GPU，耗时不含文件读取和H2D。模块单测使用float32输入特征（AMP上下文单独记录），不要混同端到端中间特征dtype。单尺度时间不能简单相加得到完整模型时间。FLOPs仅为torch profiler支持算子的部分计数，FFT/SSM/激活等未完整覆盖，绝不能把该值写成总FLOPs。

笔记本接电、固定性能模式和后台负载，交错/重复各方法测量，报告硬件和软件版本；本次模拟profile是功能检查，不是发表级效率结论。

## 后续文献模块接入

新模块遵循 `pair BCHW -> (corrected_a, corrected_b, fused_BCHW)` 与标量 `aux_loss` 合约，在rsbench/fusion.py显式注册。必须保存作者源码及提交、注明输入/输出转换、检验所有参数参与梯度、计入适配投影开销。分类CLS-token模块不能直接冒充像素分割模块。

文献表中CMFNet/FTransUNet属于多尺度/Transformer移植组；MFT/PHFNet/FusAtNet需独立分类或明确分割适配；MCF-Mamba/MSFMamba须核查CUDA selective-scan兼容及真实算子后接入；M²-DINO/MFNet/MoBaNet需单独骨干冻结和适配器赛道；OmniSat/AnySat不能混入同预训练预算模块排名。目前未注册这些论文名称，调用会明确报错，不提供伪Mamba/伪适配器结果。

依据：
- https://github.com/whu-pzhang/ASANet
- https://github.com/RanFeng2/PAD
- https://github.com/huaaaliu/RGBX_Semantic_Segmentation
- https://github.com/YimianDai/open-aff
- https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html
- https://learn.microsoft.com/en-us/windows/wsl/filesystems


## 2026-10-13：PIE 真实数据已接入

`configs/pie_regions.yaml` 和 `configs/pie.yaml` 已配置真实数据，采用按文件名分区隔离的 PIE_FILENAME_REGION_HOLDOUT_V1 协议，训练/验证/测试分别 2128/1167/1570 对。
训练集归一化和标签已填写；六类中 0 参与评测。原作者两份清单单独保存，不与此协议混用。
完整验证与空间独立性限制见 [数据接入报告](reports/pie_preparation/READY.md)。
在 WSL 项目目录中运行：`python run.py --config configs/pie_regions.yaml --method concat --seed 2026 --output runs/pie_regions_concat_seed2026`。


## 2026-10-13：模块与精度—效率记录审核

完整结论见 [审核报告](reports/module_audit/AUDIT.md)。当前接入文献表 4 行、5 种模块配置，100 个模块等价设置通过；不是论文整网复现。
已恢复 iAFF 注册分支，修正 AMP 模块计时输入类型，补齐源码提交、隐含融合参数、分项损失、包版本、数据指纹和检查点关联。
`tools/sweep.py` 默认在每次训练后分别记录 FP32/AMP 效率；`run.py` 单独执行仍只训练。精度模式与效率模式在 CSV 分列，不把 AMP 精度误称 FP32 精度。
计时 FLOPs 为部分算子统计，不用于完整 GFLOPs 排名。旧 iAFF 参数与旧 AMP 模块计时结果不可混入新结果。


## 训练速度候选配置

真实PIE batch16更新已验证，使用 configs/pie_fast_candidate.yaml。学习率/轮数仍需验证集校准；原batch2配置保留。
512合成输入的batch8/16均通过，WHU真实数据尚未接入。详见 [训练配置说明](reports/training_tuning/TRAINING_CONFIGURATION.md)。
AMP溢出现在会跳过对应更新并减小scale，跳过时scheduler不推进；history.json记录amp_skipped_updates和amp_loss_scale。


## 2026-10-14：GFLOPs 输出

measure_efficiency.py 新增整网与各融合尺度 GFLOPs_partial_per_image/per_batch，并保留原始 operator_FLOPs_partial_per_batch。sweep.py 的新进程将这些值写入 summary.csv。
计数为 torch.profiler 支持的算子部分估计，卷积/矩阵乘法按一次乘加=2 FLOPs；1 GFLOP=1e9 FLOPs。它不是吞吐率 GFLOP/s，也不是包含 FFT/SSM/归一化/插值等所有运算的完整复杂度。每个profile保存已计数算子与无估计的算子名；无估计列表不等于缺失计算量。
旧文件无需重训、无需重新测时即可导出整网部分GFLOPs：
```bash
.venv/bin/python tools/export_gflops.py --root runs --output reports/gflops/current_results.csv
```
此命令只读取完成的真实数据效率文件与test_metrics，保留每个checkpoint/精度/输入大小，不覆盖原始测量与summary.csv；旧文件的模块GFLOPs未测量时留空。可在新实验完成后重复导出。已启动的sweep进程不会热更新写表逻辑；它后续启动的测量子进程会输出新GFLOPs字段，统一表由上述导出命令生成。

GFLOPs统一用FP32_REFERENCE前向，独立于FP32/AMP测速，避免AMP下profiler记录差异被解释为结构复杂度差异。旧AMP测量导出时仅在checkpoint/config哈希、输入尺寸和batch完全相同时关联同目录FP32文件；找不到可信FP32参考则GFLOPs留空，标UNAVAILABLE_LEGACY_AMP。原始计数文件不修改。CSV另存FLOPs_measurement_source用于追溯。


## 2026-10-15：九配置L3无反馈主组

新增Mean/Concat/ESANet-SE/AFF/iAFF/PHFNet-AMF/CMX/ASANet/SA-Gate的统一三种子计划。
详见[源码核对、实验缺口及运行说明](reports/nine_config_setup/SETUP.md)。
默认`.venv/bin/python tools/nine_benchmark.py`仅生成计划，显式`--execute`才开始补齐训练。
新增方法ID为`esanet_se`、`phfnet_amf`、`sa_gate`；已有Mean为`mean`。


## 2026-10-16：WHU数据接入就绪

已生成4480/1120/1400裁块的固定train/val/test、训练集统计和21000文件指纹，九方法batch16 AMP与512验证前向通过。详见[接入完成记录](reports/whu_preparation/READY.md)。主配置为`configs/whu_main100.yaml`，`configs/whu.yaml`同步更新；原WHU未就绪描述为历史状态。此次未启动WHU正式训练。


## 完整融合适配版本 FAITHFUL_FUSION_R18_V1

标准双流 ResNet18 上的 CMFNet、FTransUNet、PHFNet、MFT 完整融合移植，使用论文各自读出而非额外统一 FPN。入口为 `tools/faithful_benchmark.py`，配置位于 `configs/faithful/resnet18/pie/full/`。结构、不能原样兼容的部分、预训练状态和验证证据见 [实现记录](reports/faithful_r18_20261021/IMPLEMENTATION.md)。新方法单独命名；旧方法结果保留。
