> 此文件保留首轮框架验证历史。当前模块参数量、版本锁定、数据接入及效率口径以 reports/module_audit/AUDIT.md 为准；首轮删除 iAFF 分支的结论已撤回，当前保留作者注册参数。

## Material Passport

- Artifact: 遥感融合模块benchmark主框架代码验证
- Date: 2026-10-13
- Workflow: academic-research-suite / experiment-agent，用户授权代码构建与验证
- Verification Status: VERIFIED_CODE_PIPELINE；真实数据与科学结果尚未验证
- Ownership: 用户研究项目；上游模块保留作者来源与适配说明
- Data: 全部验证使用模拟数据或测试夹具，不代表WHU/PIE真实实验

## 三轮批判与修正

1. 实验设计审查：把模块移植与完整模型复现区分；固定1/16尺度与公共骨干/解码器；交互反馈、多尺度、早晚融合策略分组；不会把文献表中异构任务强制塞入同一分割模型。
2. 源码与接口审查：发现iAFF未执行的global_att2，移除死参数但保持作者前向行为；保留PAD惩罚并明确FFT float32；ASANet提取作者类而非近似重写；发现profile.py与Python标准库冲突，已重命名measure_efficiency.py；修正不可写NumPy数组转换。
3. 执行审查：验证所有注册参数参与梯度、公共初始权重一致、同步增强保持对齐、忽略标签指标正确、场景泄漏拦截，以及实际GPU的64/256尺寸AMP反向；执行完整训练选模/测试及效率脚本。

## 已验证

- Ubuntu-24.04 / WSL2；Python3.12；RTX5060 Laptop GPU，8151MiB，Windows driver581.42。
- torch2.8.0+cu128 / torchvision0.23.0+cu128；具体依赖见requirements.lock.txt。独立.venv；不修改其他项目环境。
- `python -m pytest -q`：27 passed，2个作者源码API兼容警告，无失败。
- 11种方法跑通1轮模拟数据训练、val选checkpoint、最终test输出：rgb,sar,early_concat,add,concat,aff,iaff,cmx,asanet,pad,late_logits。mean另通过前向/反向测试。
- 更新CUBLAS配置后CMX再次跑通完整模拟流程。CUDA部分池化/交叉熵仍存在非确定性，记录best-effort政策，不保证逐位复现。
- PAD 256x256 batch1 AMP效率脚本成功；加载Concat模拟checkpoint后512x512效率脚本成功。仅测量功能检查，不报告为论文结论。
- `pip check`：No broken requirements found。
- `fetch_sources.py`：保存的源码SHA256校验通过；网络无法证明源码与观察到的HEAD完全对应，commit:null明确保留，不虚构版本锁定。

## 尚需真实数据核查

- 实际文件结构、标签编码、SAR通道/位深、归一化尺度。
- train/val/test的原始场景信息及空间独立性；当前无真实数据，因此未宣称“无泄漏”。
- 预训练权重下载与真实数据训练、统一预算学习率搜索、多种子结果。
- Mamba自定义CUDA算子、基础模型适配器、多时相、分类、检测尚未纳入已验证方法；见README后续接入说明。
- 上游许可证部分受网络限制未获取；源码保留用于本地研究，发布代码前逐仓库核对授权，不以仓库公开代替许可证结论。

## 证据

WSL项目下：runs/pytest_final.log、runs/smoke_verified/summary.csv、runs/smoke_verified.log、runs/cmx_final_smoke.log、runs/pad_efficiency_smoke.json、runs/concat_checkpoint_512_smoke.json。

真实数据到位后先生成三个清单、训练统计、执行audit_data，再训练；不要使用模拟测试的精度与耗时作为真实数据结果。
