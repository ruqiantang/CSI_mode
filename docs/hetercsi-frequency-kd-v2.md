# HeterCSI Frequency KD V2：Output KD + CA-KS

更新日期：2026-11-28。V1 基准提交为 `918f499`。本文描述 V2 的固定工程实现和租赁 GPU 部署协议，不包含任何新的蒸馏性能结论。

> 本轮本地只修改代码、解析配置并运行纯 Mock 轻量测试；没有启动训练入口、Epoch、真实模型推理、真实模型反向传播、`optimizer.step`、GPU Preflight、完整数据评测或自动下载。下列训练和评测命令只能在用户明确安排的 RTX PRO 6000 租赁服务器上执行。

## 1. 范围与固定协议

V2 保留 V1 的 HeterCSI Frequency Output KD，只增加 CA-KS（Cross-Attention-based Knowledge Selection）辅助训练模块：

\[
L_{\mathrm{total}}=L_{\mathrm{GT}}+0.5L_{\mathrm{KD}}+0.1L_{\mathrm{CAKS}}.
\]

| 项目 | 固定设置 |
|---|---|
| 学生 | 原始 Full UPA Base，保持 V1 初始化 Checkpoint |
| 教师 | 冻结的 HeterCSI 官方公开权重 |
| 任务 | Frequency，前 16 个子载波可见，后 16 个子载波待恢复 |
| `lambda_kd` | 0.5，沿用 V1 |
| `lambda_caks` | 0.1，预先固定的工程配置，**不是调优或最优性验证结果** |
| Epoch / batch size | 5 / 128 |
| 优化 | AdamW，学习率 `1e-5`，weight decay 0.05，无 warmup，cosine scheduler |
| 梯度裁剪 / precision | 1.0，学生与 CA-KS 分别裁剪 / TF32 |
| AWGN / 监督目标 | 20 dB / 干净 CSI |
| 随机种子 | 17、42、73 |
| 本轮训练组 | 只训练 D；A/B/C 使用 V1 正式结果，不重复训练 |

项目内没有找到 Tiny-WiFo 的 CA-KS 原始实现。本实现是针对 HeterCSI 与 Full UPA 物理 Token 网格的结构适配，不声称逐项复现 Tiny-WiFo 论文。没有增加 CA-KS 之外的特征蒸馏、AL-PL、λ 搜索或额外消融。

## 2. 特征层与物理位置对齐

| 项目 | Full UPA 学生 | HeterCSI 教师 |
|---|---|---|
| 提取位置 | `decoder_norm` 输出、`pred` 之前 | 官方 `decoder_norm` 输出、`decoder_pred` 之前 |
| 隐藏维度 | 512 | 512 |
| 完整 Token 网格 | `[B,4,8,4,8]`，即 1024 Token | `[B,4,8,8]`，即 256 Token |
| Patch 含义 | 4×4 TF、单天线 | 4×4 TF、四个相邻 flattened 天线 |
| 后一半频率目标 Token | 512 | 128 |
| 梯度 | 保留学生计算图 | `no_grad` 并 detach |

学生的坐标顺序为 `(time patch, frequency patch, Nh, Nv)`。教师坐标顺序为 `(time patch, frequency patch, antenna patch)`，其中每四个相邻学生天线 Token 归属于同一个教师 antenna patch。`student_to_teacher_patch_indices()` 记录这种物理归属，但不将教师特征复制四份，也不把它作为硬注意力分配。

CA-KS 只从两个完整网格中选取 Frequency 目标 Token：学生目标特征形成 Query，教师目标特征形成 Key 和 Value。投影维度固定为 256，8 个注意力头；`output` 投影将选择后的教师知识映射回学生 512 维特征空间。输出仍在学生 Query 的位置上读取，因此余弦损失比较的是相同学生物理位置上的 `F_s` 与 `F_select`，不依赖两侧 Token 数相同。

\[
Q=W_qF_s,\quad K=W_kF_t,\quad V=W_vF_t,
\]
\[
A=\operatorname{Softmax}(QK^T/\sqrt{d}),\quad F_{\mathrm{select}}=AV,
\]
\[
L_{\mathrm{CAKS}}=\operatorname{mean}(1-\operatorname{CosineSimilarity}(F_s,F_{\mathrm{select}})).
\]

Softmax 和余弦归一化使用 float32。只对目标 Token 计算损失；可见 Token 不进入 Query、Key、Value 或特征损失。隐藏维度通过可学习线性投影处理，禁止裁剪、重复或任意 reshape 来伪装维度匹配。

## 3. 掩码、防泄漏与随机状态

- 教师和学生接收同一个 `output["target"]` 带噪 CSI 与同一个 Full UPA Frequency Token Mask。
- V1 的 `student_mask_to_hetercsi()` 逐样本检查四天线 Patch 内掩码一致，并要求教师网格严格对应最后四个 frequency patches，即原网格最后 16 个子载波。
- HeterCSI 官方 `mask_strategy="freq"` 的固定分支继续使用 V1 已核验的确定性掩码；V2 在单次教师前向中同时取得预测与 Decoder 特征，并逐值比较官方返回掩码和桥接掩码。比较只是独立断言，不用于修复或替换官方掩码。
- 教师 Decoder 在 Transformer blocks 前已恢复 learned mask tokens，因此最终 `decoder_norm` 特征覆盖目标位置。教师输入打包后先移除被遮挡 Patch，目标特征只依赖可见 Encoder 上下文、位置表示和 learned mask tokens；干净 `H` 只进入 GT/KD 损失，不进入教师。
- 远端 `frequency_ca_ks_preflight()` 会同时扰动教师预测和特征两条路径的隐藏输入，任一输出发生变化都会停止正式训练。真实 HeterCSI 的零泄漏结论必须以此远端检查为准，不能由 Mock 测试替代。
- 教师始终为 eval，所有参数 `requires_grad=False`，教师前向位于 `torch.no_grad()`。教师预测与特征均 detach，训练与续训 Checkpoint 都不保存教师状态。
- V2 教师特征调用与 V1 一样保存并恢复 Python、NumPy、Torch 和 CUDA RNG 状态。教师与 CA-KS 的初始化分别使用独立 RNG 隔离区，不能改变学生 AWGN、Frequency Mask、DataLoader 顺序或 dropout 的既有随机流。

## 4. 梯度流向与训练记录

学生 Full UPA 和 CA-KS 可训练，HeterCSI 冻结。CA-KS 通过两条路径影响学生：学生特征直接参与余弦距离，同时经 `W_q` 影响注意力选择及 `F_select`。因此损失不是只更新辅助模块的独立输出。

学生和 CA-KS 位于同一个 AdamW 的两个参数组，沿用相同基础学习率和 scheduler。学生保持 V1 的独立梯度裁剪合同，CA-KS 另行裁剪。远端 preflight 在首个 Epoch 前使用 `autograd.grad` 单独检查 CA-KS 损失是否向学生最后一个 Decoder block、`decoder_norm` 和辅助投影产生有限、非零梯度，再检查总损失梯度与教师冻结状态。

训练历史分别记录 GT、Output KD、CA-KS 和总损失，以及注意力 mean/std/max/entropy、Query/Key-Value Token 数、四任务验证 NMSE、训练耗时、峰值显存和最佳验证 Epoch。`lambda_caks=0.1` 不因这些统计而调整。

## 5. Checkpoint 与部署参数量

| 文件 | 用途 | 内容 |
|---|---|---|
| `best.pt` | 最终学生推理 | 仅学生 `state_dict`、Epoch、20 dB 和配置/实验元数据 |
| `last.pt` | 可复现续训 | 学生、CA-KS、optimizer、scheduler、GradScaler、RNG 和训练元数据 |

`best.pt` 的 `checkpoint_kind` 为 `full_upa_student_inference`。`last.pt` 为 `full_upa_ca_ks_training`，评测入口会拒绝它，也会拒绝 V1 Checkpoint、包含教师/CA-KS/optimizer 顶层状态的文件和不符合精确字段合同的文件。`best.pt` 中的 `ca_ks` 元数据只是固定损失配置，不是 CA-KS 权重。

- Full UPA 学生参数量保持 **21,326,720**，训练入口和评测入口均强制检查。
- CA-KS 辅助参数量为 **525,568**，只用于训练，不计入部署学生。
- 正式评测不构造 HeterCSI 或 CA-KS，模型仍调用原始 `UPAMAE`，原四任务接口和参数规模不变。
- 完整 Checkpoint、逐样本 JSON、训练日志和大型结果文件只放 `runs/hetercsi_frequency_kd_v2/`，不上传 Git。

## 6. 数据与固定资产

沿用 V1 正式数据角色，不能按文件名猜测用途：

| 角色 | 文件 | 样本数 | SHA256 |
|---|---|---:|---|
| 训练 | `X_train.mat` | 9000 | `67c846f915f2ebed9232ce36ea0569b4b230465053a9d823a12cf2526fe66802` |
| 验证 / 选最佳 Epoch | `X_test.mat` | 1000 | `8d8f2b2026f2441a31820a03d7706d0517a978eb342c7c7ed7fd2ee6db56f11b` |
| 最终测试 | `X_val.mat` | 2000 | `d1efd39fe9ceda50dd6571aeb1a70f4907c83599d335559e947fec430f2dfc6d` |

固定模型资产：

- 原始 Full UPA 初始化 SHA256：`b6239f53009c3be6686673f69987d5c47605b04d8be896820dfdc8d1cd96e28d`。
- HeterCSI `heter_inference.pth` SHA256：`afa4adfbc81a417d87d34ea8795a95e48384cc2887fffbc193a17233485f6a2c`。
- 教师准入使用 Git 追踪的 `docs/results/hetercsi-frequency-kd/teacher-admission-summary.json`。全新克隆不依赖该摘要 `source_report` 指向的本地 `runs/` 文件。
- 正式训练入口核验实际验证集、学生初始化和教师权重 SHA256；教师权重还需匹配 `configs/d4_public_candidates.json`。V2 每个种子都从上述原始学生权重开始，不能从 V1 的最佳蒸馏权重开始。

## 7. 租赁 GPU 训练命令

先在全新克隆中安装项目依赖，并按 V1 文档从受控资产源准备教师源码/权重、学生初始化和三份 MAT 文件。本文不自动下载这些大型资产。下面变量均指向服务器上的外部资产，不依赖本地 `runs/` 输入：

```bash
export CSI_V2_ASSETS=/path/to/d4-public-candidates/assets
export CSI_V2_DATA=/path/to/D4
export CSI_V2_STUDENT=/path/to/full-upa-base/best-inference.pt
export CSI_V2_RUNS=/path/to/runs/hetercsi_frequency_kd_v2
```

三个种子分别使用独立目录。以下均为完整命令，只能在新 RTX PRO 6000 租赁服务器上由用户明确执行：

```bash
.venv/bin/python -u scripts/train_frequency_kd_v2.py \
  --config configs/full_base_geometry.yaml \
  --v2-config configs/hetercsi_frequency_kd_v2.yaml \
  --student-init "$CSI_V2_STUDENT" \
  --train-data "$CSI_V2_DATA/X_train.mat" \
  --val-data "$CSI_V2_DATA/X_test.mat" \
  --output-dir "$CSI_V2_RUNS/seed_17" \
  --teacher-assets "$CSI_V2_ASSETS" \
  --teacher-checkpoint "$CSI_V2_ASSETS/weights/heter_inference.pth" \
  --candidate-config configs/d4_public_candidates.json \
  --admission-report docs/results/hetercsi-frequency-kd/teacher-admission-summary.json \
  --seed 17 --device cuda:0 --confirm-rented-gpu
```

```bash
.venv/bin/python -u scripts/train_frequency_kd_v2.py \
  --config configs/full_base_geometry.yaml \
  --v2-config configs/hetercsi_frequency_kd_v2.yaml \
  --student-init "$CSI_V2_STUDENT" \
  --train-data "$CSI_V2_DATA/X_train.mat" \
  --val-data "$CSI_V2_DATA/X_test.mat" \
  --output-dir "$CSI_V2_RUNS/seed_42" \
  --teacher-assets "$CSI_V2_ASSETS" \
  --teacher-checkpoint "$CSI_V2_ASSETS/weights/heter_inference.pth" \
  --candidate-config configs/d4_public_candidates.json \
  --admission-report docs/results/hetercsi-frequency-kd/teacher-admission-summary.json \
  --seed 42 --device cuda:0 --confirm-rented-gpu
```

```bash
.venv/bin/python -u scripts/train_frequency_kd_v2.py \
  --config configs/full_base_geometry.yaml \
  --v2-config configs/hetercsi_frequency_kd_v2.yaml \
  --student-init "$CSI_V2_STUDENT" \
  --train-data "$CSI_V2_DATA/X_train.mat" \
  --val-data "$CSI_V2_DATA/X_test.mat" \
  --output-dir "$CSI_V2_RUNS/seed_73" \
  --teacher-assets "$CSI_V2_ASSETS" \
  --teacher-checkpoint "$CSI_V2_ASSETS/weights/heter_inference.pth" \
  --candidate-config configs/d4_public_candidates.json \
  --admission-report docs/results/hetercsi-frequency-kd/teacher-admission-summary.json \
  --seed 73 --device cuda:0 --confirm-rented-gpu
```

`--validate-only` 可在模型执行前检查配置、路径和准入报告结构；它不打开 MAT/checkpoint 内容、不计算大型文件 SHA256、不构造模型，也不要求 GPU。断点续训使用与原种子完全相同的正式命令并增加 `--resume`，只读取该目录的辅助 `last.pt`，总 Epoch 仍为 5。

训练入口没有 CPU/MPS 回退、smoke 训练、λ 搜索或特征层选择参数。必须同时提供显式 `--device cuda:N` 和 `--confirm-rented-gpu`，授权检查先于数据、权重、完整模型、输出目录和 GPU Preflight。

## 8. 四任务评测命令

训练内部仅用 1000 样本验证集的 Frequency clean-target NMSE 选择每个种子的 `best.pt`。可选的独立验证复评命令为：

```bash
.venv/bin/python -u scripts/evaluate_frequency_kd_v2.py \
  --checkpoint "$CSI_V2_RUNS/seed_17/best.pt" \
  --input "$CSI_V2_DATA/X_test.mat" --split validation \
  --output "$CSI_V2_RUNS/summaries/seed_17-validation.json" \
  --batch-size 2 --seed 17 --device cuda:0 --confirm-rented-gpu
```

只有三个种子的配置、最佳验证 Checkpoint 和报告字段全部冻结后，才允许对 2000 样本最终测试集进行正式评估。每个冻结的 D Checkpoint 只执行一次，不得用测试集重新选择 Epoch、特征层、投影维度或超参数：

```bash
.venv/bin/python -u scripts/evaluate_frequency_kd_v2.py \
  --checkpoint "$CSI_V2_RUNS/seed_17/best.pt" \
  --input "$CSI_V2_DATA/X_val.mat" --split test --allow-test \
  --output "$CSI_V2_RUNS/summaries/seed_17-test.json" \
  --batch-size 2 --seed 17 --device cuda:0 --confirm-rented-gpu
```

seed 42 和 73 使用各自冻结的 `best.pt` 与不存在的输出路径执行同一命令。评测协议固定为 `d4-official-aligned-v2`、四任务、batch size 2、fixture seed 17、20 dB AWGN，同时报告 clean/noisy target NMSE、每任务耗时、总耗时和 CUDA 峰值显存。输出已存在时拒绝覆盖。

## 9. 最终报告协议与当前状态

最终测试完成后，应填入每个 D seed、三种子均值和样本标准差，并保留 A/B/C 的 V1 正式结果：

| 模型 | Temporal | Frequency | Random | Antenna |
|---|---:|---:|---:|---:|
| A：原始 Full UPA | 0.0273518811 | 0.0866450781 | 0.1179747756 | 0.1429164472 |
| B：继续训练，三种子均值 | 0.0273899859 | 0.0865073306 | 0.1181623707 | 0.1428773465 |
| C：V1 Output KD，三种子均值 | 0.0273883709 | 0.0836802582 | 0.1176572861 | 0.1436669528 |
| D：V2 Output KD + CA-KS | 待正式实验 | 待正式实验 | 待正式实验 | 待正式实验 |

最终报告还需给出 D 的逐 seed 数值、均值、样本标准差、参数量、训练耗时、峰值显存和学生推理耗时。NMSE 越低越好；相对 V1 的改善为 `(C-D)/C×100%`，相对 B 的改善为 `(B-D)/B×100%`，并按相同 seed 对照。重点检查 Frequency 是否在 V1 基础上继续改善，以及 Antenna 是否缓解 V1 的小幅退化；不能只展示最优任务或最优种子。

当前没有 D 的训练或测试结果。上表 A/B/C 数值来自 `docs/results/hetercsi-frequency-kd/frequency-kd-v1-results.json`，不是本轮新增实验。

## 10. 本地检查与远端待验收事项

本轮新增纯 Mock 测试覆盖目标 Token 选择、注意力归一化、物理掩码/Patch 归属、余弦尺度不变性、Hook 计算图保留、Mock 教师隐藏输入隔离、RNG 恢复、固定辅助参数量和部署 Checkpoint 合同。最终结果为两个新增测试文件共 **10 passed**；测试不调用 `backward`、`autograd.grad`、`train_epoch` 或 `optimizer.step`，未运行完整 pytest。

静态检查完成：8 个 Python 文件 AST 解析通过；V2/Full UPA YAML 与准入/候选 JSON 解析通过；局部相对导入目标存在；训练和评测入口的 CUDA 授权先于数据、checkpoint、模型、输出与 Preflight；文档参数、三个种子和固定资产哈希与代码一致；V2 文件无行尾空白。Git 跟踪文件无修改，V1 源码和历史结果保持原样。

以下事项无法由本地静态检查或 Mock 代替，必须在租赁 GPU 正式 Epoch 前确认：

- 真实 HeterCSI 权重的 Decoder 特征形状、有限性和隐藏目标零泄漏。
- CA-KS 到真实学生 Decoder 的有限非零梯度、教师梯度为空及总损失梯度。
- 真实 checkpoint strict-load、三种子各一次完整 Epoch 保存和可复现续训。
- batch 128 在 RTX PRO 6000 上的实际峰值显存、吞吐和数值稳定性。
- 验证集最佳 Epoch、最终四任务 NMSE、CA-KS 科学收益及 Antenna 权衡。

若远端 preflight 发现特征泄漏、物理掩码不一致、异常损失或学生梯度缺失，入口会在首个 Epoch 前失败，不能绕过检查继续训练。
