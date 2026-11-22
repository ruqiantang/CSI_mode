# CSI 公开预训练权重与 D4 对比筛选

核查日期：2026-11-11。审计对象为当前本地工作区（包含已有未提交改动），GitHub origin 为 https://github.com/ruqiantang/CSI_mode.git 。本次不重复推荐已完成的 Full、WiFo、WiFo-2。

**结论范围：目前核查的 2026 正式期刊论文中，没有一项已经同时通过“真实公开权重、版本对应、同任务 D4 无训练推理”的全部验收。Adaptive 3D-RoPE 与 HeterCSI 已完成公开模型参数下载、严格加载与真实 D4 四任务小样本推理，均为 B 类；建议优先扩展到完整测试。两者目前只核实到 2026 arXiv 预印本，且 D4 是否参与其预训练仍需核实；HeterCSI 的公开版本与论文最终训练轮次对应关系也有限制。LWM-Temporal 有正式 ICC 2026 论文与可加载权重，但公开配置与论文存在差异，且 D4 小样本结果欠佳，不列为优先性能基线。**

## 1. 当前仓库的实际协议

| 项目 | 代码核查结果 |
|---|---|
| Full 原生输入 | complex `[B,T,K,Nh,Nv]=[B,16,32,4,8]` |
| 共同比较接口 | float32 IQ `[B,2,T,A,K]=[B,2,16,32,32]`，实部/虚部在第二维 |
| 原始 HDF5 | `[K,N,T,B]`；取样后重排为 `[T,K,N]`，再恢复 `4×8` UPA |
| 训练 | `D4/X_train.mat`，9000 |
| 验证/选 checkpoint | `D4/X_test.mat`，1000 |
| 最终测试 | `D4/X_val.mat`，2000 |
| 文件名陷阱 | 文件名的 test/val 与实际角色相反；不能直接按名字交换数据划分 |
| 数据预处理 | `prepare_d4.py` 只做无损轴变换；`_normalise_complex_array` 是复数存储转换，不是幅度归一化 |
| 数据幅度 | 本地 8 个真实验证样本的复数均方功率均约 0.999938965，源数据已基本单位功率 |
| 时间预测 | 前 8 帧观测、后 8 帧预测，遮挡 50% |
| 频率预测 | 前 16 个子载波观测、后 16 个预测；这是连续频带外推，不是梳状插值 |
| 随机重建 | 统一测试按 `4×4×4` 的时间/天线/频率物理块；256 块保留 38、遮挡 218，实际 85.15625% |
| 天线维重建 | 随机遮挡 8 个连续四天线组中的 2 组，即 8/32；全时间、全频率遮挡相同天线。不是独立随机抽 8 根 |
| 噪声 | 同一 CPU 生成的 20 dB AWGN；按 batch 的 IQ 均方功率定标；所有模型复用完全相同的噪声、掩码 |
| 随机性 | seed 17；batch 2；任务/样本位置决定固定 fixture seed；FP32 |

Full 原生训练的空间/随机掩码与共同比较的块掩码不能混写：上述是已完成统一比较所用协议。Full 原生 token 按单根天线及时间/频率 `4×4` 划分；基线统一物理遮挡仍可映射到这些 token。

主指标实现为逐样本、只在隐藏区域计算复数误差能量比，再在线性域取平均：

\[
 r_i=\frac{\sum_{\Omega_i}|\hat H_i-H_i|^2}{\sum_{\Omega_i}|H_i|^2},\quad
 \mathrm{NMSE}=\frac1N\sum_i r_i,\quad
 \mathrm{NMSE(dB)}=10\log_{10}(\mathrm{NMSE}).
\]

不是整批总能量之比，也不是先计算逐样本 dB 再平均。现有 `nmse_noisy_target` 和 `nmse_clean_target` **都使用加噪输入**，区别是参考目标带噪/干净，不能把后者写成“无噪输入实验”。如增加无噪输入一组，所有模型都应单独跑同一组 clean-input fixture。

实现依据：[`data.py`](../src/wifo_upa/data.py)、[`official_comparison.py`](../src/wifo_upa/official_comparison.py)、[`prepare_d4.py`](../scripts/prepare_d4.py)、[`compare_official_baselines.py`](../scripts/compare_official_baselines.py)。

本机目前只有 `data/d4-comparison/validation-smoke.npz` 的 8 个真实验证样本；已与远端 loader 的 0–7 号样本核验一致。本次小样本运行不能称为 2000 样本最终测试。该文件 SHA256：`f4ebee4357564a7e333420771b7b4a8101ce2e61cb8815afa9341f846defb0b3`。

## 2. 2026 年正式发表候选的筛选结果

| 模型/论文 | 正式发表证据 | 官方代码/项目 | 权重证据 | 当前等级 |
|---|---|---|---|---|
| ContraWiMAE — *A Multi-Task Foundation Model for Wireless Channel Representation Using Contrastive and Masked Autoencoder Learning* | JSAC 2026，[DOI](https://doi.org/10.1109/JSAC.2026.3677157) | [GitHub](https://github.com/BerkIGuler/WirelessContrastiveMaskedLearning) | checkpoint 目录只有 `.gitkeep`；Releases 为空；作者 HF 模型列表为空；HF 数据集树未发现权重。README 的 `path/to/checkpoint.pth` 是占位符 | C：未找到真实权重 |
| LAETwin-XL — *Digital Twin-Based Channel Generation Toolchain and Foundation Model for Low-Altitude XL-MIMO* | JSTSP 2026，[DOI](https://doi.org/10.1109/JSTSP.2026.3705369) | [GitHub](https://github.com/Lmyxxn/LAETwin-XL)、[项目页](https://lmyxxn.github.io/6GXLMIMODatasets/) | 仓库为数据生成代码；HF 提供数据集压缩包，未核实到模型 checkpoint | C：未找到模型权重/完整推理发布 |
| Full-Domain Coupler — *Full-Domain Coupler: A Wireless Native Neural Backbone for Channel Representation and Deduction* | Engineering，2026-10，[DOI](https://doi.org/10.1016/j.eng.2026.09.010) | [GitHub](https://github.com/XIronMan0220/Coupler-Channel-Deduction) | [官方 Drive 目录](https://drive.google.com/drive/folders/1txq8lt7TbZAF9zNReNRpWBAvzefrBs-I) 能列出 `exp-pretrained.tar.gz`，5,267,388,606 bytes；[具体文件](https://drive.google.com/file/d/1iPGXD0BJ8cj82wxXPNvWJ6J_Za20n-vM/view)。未下载、未验压缩包内部权重 | C：观测条件不匹配，权重内容未验 |
| MUSE-FM — *Multi-Task Environment-Aware Foundation Model for Wireless Communications* | TWC 2026，[DOI](https://doi.org/10.1109/TWC.2026.3708709) | 本次未核实到官方完整推理发布 | 未核实具体 checkpoint | C：证据不足 |
| CARP — *Consistency-Aware Robust Pretraining for Multi-Task Wireless Foundation Model* | TCOM 2026，[DOI](https://doi.org/10.1109/TCOMM.2026.3742853) | 本次未核实到官方完整推理发布 | 未核实具体 checkpoint；部分 GitHub 查询遇到限流，不能据此断言作者未发布 | C：证据不足 |
| *Reducing Pilots in Channel Estimation With Predictive Foundation Models* | TCOM 2026，[DOI](https://doi.org/10.1109/TCOMM.2026.3698937) | [论文](https://arxiv.org/abs/2512.15562) | 论文使用通用 TimesFM；公开 TimesFM 权重不等于公开该论文完整 CSI 推理模型 | C：未通过 CSI 任务实现/权重门槛 |
| WirelessGPT — *A Generative Foundation Model for Multi-Task Integrated Sensing and Communication* | JSAC 2026，[DOI](https://doi.org/10.1109/JSAC.2025.3640156)；DOI 含 2025 不代表期刊卷期为 2025 | 本次未核实到官方完整推理发布 | 未核实具体 checkpoint | C：证据不足 |
| DS-1.5B — *Lightweight LLM-based End-to-End CSI Prediction for MIMO-OFDM Systems* | Radioengineering 35(3):392–406，2026-09，[DOI](https://doi.org/10.13164/re.2026.0392) | [论文指向的 GitHub](https://github.com/cjx12363/DS-1.5B) | README 声称从 Releases 下载 `model.pth` / `U2D_model.pth`，但 [Releases 页面](https://github.com/cjx12363/DS-1.5B/releases) HTTP 200，明确显示 “There aren’t any releases here”；Git tags 和 HF 作者模型列表均为空 | C：未实际发布所指向的权重；固定 48 子载波、16→4 也不匹配当前任务 |
| LWM-Temporal — *Sparse Spatio-Temporal Attention for Wireless Channel Representation Learning* | **ICC 2026 会议**，不是期刊；[DOI](https://doi.org/10.1109/ICC59461.2026.11586824) | [官方 HF 代码仓库](https://huggingface.co/wi-lab/lwm-temporal) | 完整下载并 strict-load 成功，但公开配置与论文位置编码不一致 | C（当前主推荐）；技术上可做 B 类带限制的时间预测试验 |

上述期刊题名、venue、年份与 DOI 均经 Crossref DOI 记录核对。未核实到代码/权重不等同于断言全网不存在；也没有把 API 限流当作权重不存在的证据。没有通过权重/任务门槛的论文不按原论文绝对 NMSE 排名。

Coupler 的代码要求完整历史 CSI 加当前目标时刻的 `3×3` 稀疏导频，再映射至 `32×32` 信道。时间预测的未来帧没有这些导频；另外三种 D4 掩码下，历史 CSI 本身也不完整。当前没有与四项公共观测条件一致的原生推理路径，因此不因为输出尺寸碰巧是 `32×32` 就认定可比。

部分正式期刊候选的原文性能也已核对，但性能好不能替代权重与任务兼容性要求：

| 模型 | 真实论文结果与条件 | 来源版本及解释 |
|---|---|---|
| MUSE-FM | 信道估计 SNR=20 dB：−10.45 dB，等效 NMSE 0.090157；同表 CE-ViT −10.11 dB，差 0.34 dB；模型 134.44M 参数 | [arXiv v2 第 10 页 Table IV](https://arxiv.org/pdf/2509.01967v2#page=10)，已渲染核表；这是信道估计，不是 D4 50% 时间预测，不能将单任务 Env-aware FM(s) 的 −11.41 dB 冒充 MUSE-FM |
| LAETwin-XL | 44.19M、50 diffusion steps；跨 mask ratios 的信道外推平均 −30.08 dB，等效 NMSE 0.000981748 | [arXiv v2 第 14 页 Table IV](https://arxiv.org/pdf/2606.14114v2#page=14)，已渲染核表；其低空 XL-MIMO 数据、任务及平均口径与 D4 不同，不构成公平排名 |
| DS-1.5B | TDD full-shot、100 km/h：NMSE 0.059，换算 −12.29148 dB；CNN 0.088；降低约 33%；0.15M 是 LoRA 参数，全部可训练参数为 19.66M | [出版社 PDF 第 11–12 页 Table 5 及正文](https://www.radioeng.cz/fulltexts/2026/26_03_0392_0406.pdf#page=12)；另有 UMa→UMi 零样本迁移实验，但不等于当前 D4 适配已成立 |

ContraWiMAE、CARP、WirelessGPT 等未通过权重门槛的项目，不补造未核验的 NMSE/参数量；这里没有用摘要中的优势主张替代实验表格。

## 3. 已完成小样本运行验收的两个候选

### Adaptive 3D-RoPE

- 论文：*Adaptive 3D-RoPE: Channel-Driven Rotary Positional Embedding for Wireless Foundation Models*，2026 arXiv，v2 2026-09-14。[arXiv DOI](https://doi.org/10.48550/arXiv.2605.00968)。题名依据 v2 PDF 首页；arXiv 摘要页元数据/项目资料仍使用 *Adaptive 3D-RoPE: Physics-Aligned Rotary Positional Encoding for Wireless Foundation Models*。两者为同一 arXiv ID 的题名差异。PDF 的 TWC 模板页眉不能当作正式录用证据。
- 官方代码：https://github.com/zcy8998/adaptive-3d-rope ，核查 commit `def2f4829e15a4d0b5c078ad69de5ac45da9bd4c`。
- 方法：时间/频率/天线三轴 RoPE，利用可见 token 标准差调制 rotary 频率；与几何位置、相对注意力研究高度相关。它的第三轴是天线索引，不等于原生 `Nh,Nv` 两个物理空间轴。
- 官方权重版本：`proposed_std_only/checkpoint-149.pth`，150-epoch 配置，epoch 字段 149；不是六个 PE 消融模型中的任意一个。
- [固定 revision 权重直链](https://huggingface.co/Chenyu8998/adaptive-3d-rope/resolve/732a99197b86f9e094d4b4500626f99cb4aecb97/checkpoints/proposed_std_only/checkpoint-149.pth)。官方文件 839,884,130 bytes，发布者 SHA256 `9c3227ee446c316ab564bc481c33d94b7ea13b7d2727c5af14beda36f6e5650b`。
- D4 适配：`[B,2,16,32,32]` → complex `[B,T,K,A]` → `[B,256,64]` complex patches；网络内部转为 real64+imag64。无需插值、补零或修改核心网络。D4 每轴均可被 patch=4 整除，grid=`(4,8,8)`。
- 时间/频率 half-mask 与当前协议一致。随机任务固定公共可见 patch 索引；天线任务使用公共随机两组索引，**不能使用原生保留前段天线的遮挡函数冒充相同协议**。后者是非学习型掩码适配，并非原论文报告的天线掩码实验。
- 无需重新训练/微调。必须加载 frozen 标准化校准 buffers，不能在 D4 上重新校准 controller。
- 两个 `token_standardizer.frozen` 已从真实 checkpoint 下载对应 ZIP member 并核对 CRC，值均为 True；证据为 `rope_frozen_buffers_verified.json`。
- 当前可测试性：**B，已完成全部 229 个模型 tensor 的原始 ZIP CRC 校验、strict-load、frozen calibration 断言与四任务真实 D4 小样本推理**。原始公开模型 tensor 保持不变；仅推理副本省略 optimizer/scaler。

原论文实证：[arXiv v2 PDF 第 12 页 Table II/III](https://arxiv.org/pdf/2605.00968v2#page=12)，已渲染核对表格。

| 项目 | 原文/核算 |
|---|---|
| 参数量 | 论文 69.963M；按公开模型定义计数 69,963,476 |
| 预训练 | 16 个 QuaDRiGa 配置 × 9000 训练样本 = 144,000；每配置 1000 验证、2000 测试；150 epochs |
| 预训练任务 | 随机 85%、时间 50%、频率 50% 掩码重建 |
| Table II Overall | −10.80 dB，等效线性 NMSE 0.083176；跨尺度三任务汇总，**不是 D4 单任务成绩** |
| Table II 消融 | 无样本调制 None：−9.04 dB；Proposed：−10.80 dB，改善 1.76 dB |
| Table III OOD | −10.77 dB；其不同测试汇总条件不能与 Table II 数值混用 |
| 实测 CSI Zero-shot | MaMIMO-UAV 随机掩码重建，0% 目标数据时 −9.15 dB；1D-APE 为 +1.43 dB，改善 10.58 dB（第 10–11 页 Fig.7 及正文） |
| 跨尺度优势 | 相对 3D-APE，天线/时间/频率尺度泛化分别改善 10.14/6.25/4.61 dB；这是“改变输入尺寸”的测试轴，不是“天线/时间/频率三种遮挡任务”各自的分数 |
| 其他数据 | DeepMIMO、Sionna、MaMIMO-UAV；部分实验使用微调，不能把微调后的 −19.89 dB 等结果写为 Zero-shot |

### HeterCSI

- 论文：*HeterCSI: Channel-Adaptive Heterogeneous CSI Pretraining Framework for Generalized Wireless Foundation Models*，2026 arXiv。[DOI](https://doi.org/10.48550/arXiv.2601.18200)。目前只核实到预印本。
- 官方代码：https://github.com/zcy8998/HeterCSI ，核查 commit `8fb833d386ccb8b901c3ec4107a389ad4e95be65`。
- 方法：异构尺寸/场景预训练，按尺度组织 batch，并用 padding/可见性双重掩码处理不同长度；可比较大规模异构预训练与 Full 几何编码的效果。
- 官方权重：40-dataset / 512-batch / bucket 版本，非 alternating/global 消融。[固定 revision 权重直链](https://huggingface.co/Chenyu8998/HeterCSI/resolve/13ac80fa82572b355b1110c4cd279657fbcd9e14/bucket_40dataset_512batch/checkpoint-149.pth)。文件 838,738,730 bytes，发布者 SHA256 `4cbd5cd6b0106835f5272a6bfae3cc1d4e63b2919dddd2fc2e51ecf31eb9790b`。
- D4 适配：T/A/K 重排为 T/K/A，分 `4³` 复数块，每块实部 64 项在前、虚部 64 项在后，即 float32 `[B,256,128]`。不能与 WiFo-2 的 interleaved IQ 顺序混用。
- 原生时间/频率任务可对齐；随机索引固定到共同 fixture；随机两个四天线组可通过同一非学习型索引选择实现，无需新网络/新权重。天线任务应明确标成额外统一掩码评估。
- 源码存在活动 `pdb.set_trace()`，评估 wrapper 需禁用断点；不改变任何网络参数。
- 无需重新训练/微调。公共 loader 自带的加噪步骤不再运行，防止重复添加 20 dB 噪声。
- 版本限制：发布者提供 epoch=149 权重，保存的参数 `epochs=200`。仅凭这些字段不能证明该权重就是论文最终 200-epoch 模型；也不能反过来断言权重无效。报告中应写明使用“作者公开的 bucket-40 checkpoint-149”。
- 当前可测试性：**B，已完成全部 203 个模型 tensor 的原始 ZIP CRC 校验、strict-load 与四任务真实 D4 小样本推理**。原始公开模型 tensor 保持不变；仅推理副本省略 optimizer/scaler。

原论文实证：[arXiv v1 PDF 第 9–10 页，Table II](https://arxiv.org/pdf/2601.18200v1#page=10)，已渲染核对。

| 项目 | 原文/核算 |
|---|---|
| 参数量 | 论文未明确给出总数；按公开模型定义计数 69,874,048 |
| 预训练数据 | 40 个 QuaDRiGa 数据集，每个 12000，9000/1000/2000；训练合计 360,000 样本 |
| 预训练任务 | 随机重建、时间预测、频率预测 |
| 论文测试 | 12 个额外配置，Indoor/RMa/UMa/UMi，多载频，20 dB 噪声，Zero-shot |
| Avg 随机重建 | HeterCSI −14.74 dB（等效线性 0.033574）；WiFo −7.55 dB；改善 7.19 dB |
| Avg 时间预测 | HeterCSI −8.68 dB（等效线性 0.135519）；WiFo −4.60 dB；改善 4.08 dB |
| Avg 频率预测 | HeterCSI −9.34 dB（等效线性 0.116413）；WiFo −4.07 dB；改善 5.27 dB |
| 泛化范围 | 多场景、载频、CSI 尺寸；主要为同一仿真工具生成，不等于已证明实测跨域效果 |

以上线性值是对论文报告的聚合 dB 作 `10^(dB/10)` 换算，不是本次 D4 实测。论文 Table II 中名为 D4 的一行也不能自动等同于用户 D4。

## 4. 为什么没有硬凑第三个

LWM-Temporal 的正式 ICC 2026 DOI 已核实，官方源码和权重在 [HF](https://huggingface.co/wi-lab/lwm-temporal)。[固定 revision 权重直链](https://huggingface.co/wi-lab/lwm-temporal/resolve/df32f4beb6c7fe11d83031edbe5d6312798b81c3/checkpoints/pytorch_model.bin)。已完整下载 1,017,487 bytes，SHA256 `90be5447ee15f13547f1d0819de4d80fc1b49c28737378824513cb293335e0be`，139 个 tensor keys，strict-load 无缺失/多余，241,634 参数。

但存在三个实质限制：

1. 论文 Table I 写 RoPE；公开 config 与 state_dict 使用 learned 位置编码，长度 2816。因此不能声称这是论文表格的同一主模型版本。
2. 论文时间任务为 10→1；D4 为 8→8。现有 autoregressive engine 可以不训练地循环 8 次，但必须标明滚动预测。32×32 全角延迟网格的 9 帧窗口需 9216 token，超过位置长度；沿用官方前 25% delay 截断后为 9×32×8=2304，才可运行。逆变换必须补回完整 32 个频率点并计入误差。
3. 原生 angle-delay 掩码不能直接等价为原始天线/频率掩码；DFT 混合了观测与未知元素。这三项任务按 N/A 处理。

已使用公开 learned-position checkpoint、原生滚动预测类、观测帧单独 FFT/归一化、前 8 delay bins、逆变换补零，在 **8 个真实 D4 验证样本** 上运行 8→8：

| 输入 | 参考目标 | NMSE | NMSE(dB) |
|---|---|---:|---:|
| 20 dB 加噪观测 | 带噪目标 | 1.003802605 | +0.016483 |
| 20 dB 加噪观测 | 干净目标 | 1.004196186 | +0.018186 |

隐藏未来 CSI 替换为大幅随机值后，预测完全不变；没有用未来真值算归一化。数值不是完整 D4 test 成绩，也不是原论文官方预测 checkpoint 的复现。

补充诊断：这 8 个样本的未来帧在前 8 delay bins 的平均能量保留率为 81.09%；仅截断并补零就有约 0.18905 的平均 NMSE 下界，个别样本保留率仅 1.49%。该诊断只用于解释适配损失，不参与选择 delay bins/调参。整体约 1.0 的结果也不能只归因于截断。

原论文公开的 [arXiv v1 第 6 页 Table II](https://arxiv.org/pdf/2603.10024v1#page=6) 的 RT 分组 0% fine-tuning 在低/中/高速度下分别为 −15.218/−12.664/−7.993 dB（等效线性 0.030075/0.054150/0.158745）；RT 100% 微调为 −17.080/−14.045/−11.545 dB，后者不是 Zero-shot。论文使用 10 个城市、每城 10000 个 T=20 序列、80/20 预训练/验证，合计 80000 训练序列。随机、矩形、梳状与时空管状掩码在角延迟域学习。RT 与 stochastic 分组中 S&H 数值相差很大，不把两组绝对 NMSE 横向合并作排名。正式发表状态依据 ICC DOI 记录；上述数值来源版本为 arXiv v1，不声称已核对出版社终稿的每个数字。

其他有权重线索但未入选的模型：

| 模型 | 公开证据 | 排除主名单的理由 |
|---|---|---|
| CSI-MAE（2026 预印本） | [DOI](https://doi.org/10.48550/arXiv.2601.03789)、[官方代码](https://github.com/GREAT-ISAC/CSI-MAE)、[HF](https://huggingface.co/GREAT-Wireless-AI/CSI-MAE) 有 safetensors 元数据 | 输入 2×256×256；公开包没有下游任务 head；像素归一化解码输出不自动等于物理 CSI。D4 输入、掩码、反归一化未通过，无训练直接测试不能认定 |
| CSI-CLIP（ICMLCN 2025） | [DOI](https://doi.org/10.1109/ICMLCN64995.2025.11140262)、[代码](https://github.com/GREAT-ISAC/CSI-CLIP)、[HF](https://huggingface.co/GREAT-Wireless-AI/CSI-CLIP) | 官方卡明确仅特征提取，无下游任务 head，必须训练 head；不输出本次所需完整 CSI |
| LLM4CP（JCIN 2024） | [DOI](https://doi.org/10.23919/JCIN.2024.10582829)、[代码](https://github.com/PKU-PCNI/LLM4CP)、[权重库](https://huggingface.co/liuboxun/LLM4CP) | 官方固定 K=48、16→4，输入/输出 Linear 尺寸固化。D4 是 K=32、8→8，仅 reshape 不够；人为重采样/滚动方案未验证，不当作直接可比 baseline |
| CSI-BERT2（TMC Online 2025） | [DOI](https://doi.org/10.1109/TMC.2025.3640420)、[代码](https://github.com/RS2002/CSI-BERT2) | 当前 recovery 流程以 magnitude 为输入/输出，默认 carrier_dim=52；不等于恢复完整复数 D4 CSI。README 指向数据压缩包，未独立验证可加载的匹配 checkpoint |
| LWM-TF（2026） | [HF](https://huggingface.co/wi-lab/lwm-tf) | log-power PUSCH 接收栅格任务；不能当作已训练好的复数 CSI 预测模型 |

这些排除项的完整权重未下载，不声称其下载/加载验收已完成。

## 5. 实际验证状态与统一比较矩阵

HeterCSI 已完成全部模型权重下载（跳过 optimizer/scaler），203 个模型 tensor 均通过原始 ZIP CRC 校验，生成 279,568,689-byte 推理副本。已 strict-load 无缺失/多余，并用真实 D4 验证样本跑通四项任务。推理副本 SHA256 为 `afa4adfbc81a417d87d34ea8795a95e48384cc2887fffbc193a17233485f6a2c`；它不是原训练 checkpoint 的整文件哈希。

Adaptive 3D-RoPE 已完成全部模型权重下载（跳过 optimizer/scaler），229 个模型 tensor 均通过原始 ZIP CRC 校验；279,985,954-byte 推理副本 SHA256 为 `533e318980b918fb94d8ab3e4146d65c578c086803f78c1cc4332beaeb84388d`。严格加载无缺失/多余，两个校准标准化器均已冻结；四任务输入输出与公共物理掩码逐项匹配，预测均有限。这里报告的是实际预训练权重推理，早期 architecture-only 的随机权重形状检查不作为性能依据。

以下为两个候选在同一份 **8 个验证样本**上的兼容性测试，输入均为 20 dB 加噪观测；不能与旧三模型的 2000 样本最终测试均值直接排名：

| 模型 | 任务 | 带噪目标 NMSE / dB | 干净目标 NMSE / dB |
|---|---|---:|---:|
| Adaptive 3D-RoPE | 时间预测 | 0.02661309 / −15.74905 | 0.01712941 / −17.66258 |
| Adaptive 3D-RoPE | 频率外推 | 0.03617727 / −14.41564 | 0.02643959 / −15.77745 |
| Adaptive 3D-RoPE | 随机块重建 | 0.04573009 / −13.39798 | 0.03619277 / −14.41378 |
| Adaptive 3D-RoPE | 天线维重建 | 1.63406605 / +2.13270 | 1.64013516 / +2.14880 |
| HeterCSI | 时间预测 | 0.03048309 / −15.15941 | 0.02103626 / −16.77032 |
| HeterCSI | 频率外推 | 0.03367089 / −14.72745 | 0.02379821 / −16.23456 |
| HeterCSI | 随机块重建 | 0.03966085 / −14.01638 | 0.03010616 / −15.21345 |
| HeterCSI | 天线维重建 | 1.30304202 / +1.14958 | 1.30569207 / +1.15841 |

两个模型四任务的隐藏值扰动检查差值均为 0。公共噪声及物理掩码 fingerprint 完全一致：`dea89441710c47b14aa8386f3659a9f942bdc118d14e974baf8edfea07cf6241`。这 8 个样本中，RoPE 的时间预测较好，HeterCSI 的频率和随机重建较好；不能推断完整测试上的排名。前三项值得继续在完整 D4 上验证；两者天线维重建误差均高于 1，甚至高于隐藏区直接预测零的 NMSE=1，不能把天线任务宣传成其已证实的优势。

| 模型 | 时间预测 50% | 频率外推 50% | 随机块重建 85.15625% | 天线维重建 25% | 权重/版本 |
|---|---|---|---|---|---|
| Full | 已完成 | 已完成 | 已完成 | 已完成 | 用户已完成训练 |
| WiFo | 已完成 | 已完成 | 已完成 | 已完成 | 已完成 |
| WiFo-2 | 已完成 | 已完成 | 已完成 | 已完成 | 已完成 |
| Adaptive 3D-RoPE | B：已跑通 | B：已跑通 | B：固定公共索引，已跑通 | B：两组索引适配，已跑通 | 真实公开 proposed_std_only；严格加载通过 |
| HeterCSI | B：原生半时间掩码 | B：原生半频率掩码 | B：固定公共随机索引 | B：外部两组索引适配 | 真实公开 bucket-40/149；论文最终版本对应关系有限制 |
| LWM-Temporal 公开 learned 版本 | 技术 B：8→8 滚动，小样本已跑；主推荐 C | N/A | N/A | N/A | 完整下载/strict-load；配置与论文有差异 |

本次没有认定新的 A 类“无需适配且已完整验收”模型。B 表示不改核心网络/不训练的适配路径；上述两项已通过公开权重运行验收，但 8 样本兼容性检查仍不能写成最终可发布的 D4 test 成绩。

统一实验需保留：数据文件哈希、测试索引、样本顺序、噪声/掩码 fingerprint、batch 2、seed 17、FP32、同一隐藏区域 NMSE、权重 revision/hash、代码 commit、任务支持声明。使用完整 2000 样本而不是最后 batch 丢弃。冻结 checkpoint，不在这 2000 样本上选模型、选掩码、选重采样参数。

还有两个不能混淆的口径：

- HeterCSI checkpoint 的预训练列表含 D1…D40，Adaptive 3D-RoPE 含 D1…D16，两者都出现 D4 名称。是否与本项目 D4 同源/同样本尚未证明。可以报告“公开预训练权重冻结推理、无目标数据微调”；**尚不能承诺 D4 绝对未见、无数据重叠的跨数据集 Zero-shot**。
- Full 是用 D4 9000 训练样本训练的模型，与多数据集预训练模型比较是“训练来源不同的统一 D4 性能比较”，不能将所有行统称同一预训练数据规模/同一 Zero-shot 条件。

## 6. 可复核材料与执行入口

原始 API/README/DOI 记录、官方仓库副本、PDF 表格截图、下载字节/哈希记录均保存在 `runs/baseline-discovery/20261111/`。此目录没有改动已完成的三模型结果。

- `checkpoint_metadata_audit.json`：只包含模型配置相关字段；不能当作完整权重加载证明。
- `heter_architecture_result.json` / `rope_architecture_result.json`：官方模型定义的形状、掩码、数据泄漏检查；随机参数，不报告性能分数。
- `lwm_smoke_result.json` / `lwm_delay_diagnostic.json`：8 样本实测与截断诊断。
- `rope_smoke_result.json` / `heter_smoke_result.json`：两个推荐候选的实际预训练推理、四任务逐样本数值、代码 commit、权重哈希、公共 fixture fingerprint。
- `weights/rope_inference.receipt.json` / `weights/heter_inference.receipt.json`：每个原始模型 ZIP member 的 CRC/SHA256、原始下载 URL 与推理副本哈希。
- `ds15_audit.json`：README 权重声明与空 Releases 页的交叉核对。
- `excluded_paper_metrics.json` / `inference_environment.json`：正式论文表格定位与本次执行依赖版本。
- `verify_mae_candidates.py`：HeterCSI/RoPE 冻结推理 wrapper，复用既有噪声、mask 和 NMSE 实现；明确区分 architecture-only 模式。
- `verify_lwm.py`：公开 LWM checkpoint 的 D4 时间滚动测试。
- `download_model_records.py`：从原始 ZIP checkpoint 按需提取所有模型 tensor，跳过 optimizer/scaler；逐 ZIP member 校验原始 CRC，并记录新 inference 文件 SHA256。**这种推理副本验证不等于原训练 checkpoint 整文件 SHA256 已核对。**

```sh
runs/baseline-assets/venv/bin/python runs/baseline-discovery/20261111/verify_mae_candidates.py heter
runs/baseline-assets/venv/bin/python runs/baseline-discovery/20261111/verify_mae_candidates.py rope
runs/baseline-assets/venv/bin/python runs/baseline-discovery/20261111/verify_lwm.py
```

前两条依赖已提取完成的 `weights/heter_inference.pth`、`weights/rope_inference.pth`；缺文件时脚本应失败，不能用随机权重代替。默认输入明确为 8 个验证样本；完整测试应传入经一致性校验的 2000 样本 IQ NPZ、`--limit 2000`，并单独保存正式结果。
