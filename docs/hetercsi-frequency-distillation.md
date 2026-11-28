# HeterCSI 到 Full UPA 的频域输出知识蒸馏

更新日期：2026-11-28。本文记录 Frequency output-level KD 的历史开发验收、V1 工程修复，以及用户明确授权后在租赁 GPU 服务器上完成的正式实验；不修改原始 baseline 结果。

> 执行约束：本地电脑始终只用于代码修改和静态检查，未启动训练入口、Epoch、真实模型反向传播、真实模型推理或 GPU Preflight，也未自动下载数据集或模型权重。正式训练、准入复现和四任务评测均是在用户明确授权后于租赁 GPU 服务器执行。本文命令只能在用户明确安排的租赁 GPU 服务器上运行，不得在本机直接运行。

此前 V1 工程修复阶段只进行了代码修改和静态检查，没有执行新的训练、Epoch、反向传播、真实模型推理、教师准入重跑、GPU Preflight 或 pytest。下文的反向传播、单 Epoch 和 Checkpoint Resume 结果均为更早开发阶段已经发生的历史事实；正式性能结果单独列在“正式实验结果与分析”中，不与工程 Smoke Test 混写。

## 当前结论

教师准入和正式 B/C 公平实验均已完成。只用 seed 17 的验证集从 `{0.05, 0.1, 0.2, 0.5}` 中选择出最佳 `lambda_kd=0.5`，随后以 seeds `{17, 42, 73}` 完成 B/C 三种子实验；最终测试未用于选参或调参。相对只使用真实 CSI 继续训练的 B，C 在最终测试上的 Frequency NMSE 平均改善 3.2680%，Random 改善 0.4274%，Temporal 基本持平（改善 0.0059%），但 Antenna 退化 0.5526%。因此 HeterCSI 确实提供了有效频域知识，同时存在轻微空间任务权衡，不能声称四任务全部提升。完整数值见 `docs/results/hetercsi-frequency-kd/frequency-kd-v1-results.json`。

在同一 1000 样本正式验证协议下，20 dB 加噪输入、干净 CSI 目标、只在后 16 个子载波计算 NMSE：

| 模型 | Frequency NMSE | NMSE(dB) | 推理耗时 |
|---|---:|---:|---:|
| Full UPA 原始 best，epoch 195 | 0.08087480 | -10.9222 | 172.51 s，CPU |
| HeterCSI 公开 checkpoint-149 | 0.03736436 | -14.2760 | 24.87 s，Apple MPS |

HeterCSI 相对 Full UPA 的验证 Frequency NMSE 低 53.7997%。两模型使用完全相同的样本、逐点噪声和频率掩码，HeterCSI 隐藏真值扰动最大输出差为 0。完整记录：`runs/hetercsi_frequency_kd/teacher-admission-validation.json`；不含逐样本数组的可追踪摘要为 `docs/results/hetercsi-frequency-kd/teacher-admission-summary.json`。耗时只反映历史 Mac 异构设备运行，不作为 GPU 推理基准。这些数值只说明教师准入，不是蒸馏效果。

租赁 GPU 服务器部署时默认使用 Git 追踪摘要作为 `--admission-report`，不依赖摘要中 `source_report` 指向的历史文件。原始完整 JSON 可继续只保留在本地 `runs/`，无需上传逐样本大 JSON 或模型权重；摘要记录的数值与哈希保持不变。正式入口会分别计算实际验证集、学生初始化和教师权重 SHA256，教师权重还需同时匹配候选配置，任一不一致均拒绝训练。`--validate-only` 只检查报告结构与准入条件，不计算这些大型文件哈希。

本次教师是已固定 SHA256 的官方公开 `bucket40 checkpoint-149`（配置记录为 200 epochs），203 个模型张量 strict-load 成功；公开包没有用于核验原始完整训练 checkpoint 的哈希，因此结论只归属于该固定公开权重，不声称它与论文最终权重完全等价。

历史 2000 样本最终测试中的 0.08664508（Full）和 0.04057799（HeterCSI）没有用于准入、选权重或调参。本次统一协议重新评测精确复现了 Full UPA 的历史四任务结果；最终测试仍未用于选择 `lambda_kd` 或 checkpoint。

## 数据与重叠审计

- D4 配置已核对为 UPA `4×8`、`T=16`、`K=32`、UMa + LoS、30–100 km/h。当前 Full 输入为 complex `[B,16,32,4,8]`；共同推理接口为 IQ `[B,2,16,32,32]`，第二维固定为实部、虚部。
- 正式训练/验证/最终测试分别为 `X_train.mat` 9000、`X_test.mat` 1000、`X_val.mat` 2000，文件名与实际角色不能混写。
- 本轮验证文件来自 WiFo 官方 HF，SHA256 为 `8d8f2b2026f2441a31820a03d7706d0517a978eb342c7c7ed7fd2ee6db56f11b`。
- 原始 CSI 不做幅度归一化。输入统一加 20 dB AWGN；指标按逐样本隐藏区域复数误差能量比，再在线性域平均。
- Frequency 固定观测前 16 个子载波、预测后 16 个，不改变为随机梳状掩码。
- HeterCSI 官方 40 数据集预训练列表包含 D4 场景配置，不能声称 unseen-D4 zero-shot。
- 已将 HeterCSI `train/D4/val_data.mat` 与当前 1000 个验证样本逐值比较；转换为 complex64 后仍不完全相同，最大复数绝对差为 3.316757。说明至少验证实现不同，但不能由此证明训练集不重叠。

## 实现

新增文件：

- `src/wifo_upa/hetercsi_teacher.py`：官方权重 strict-load、冻结/eval、D4 IQ 与 UPA 映射、相同 Frequency token mask、设备内 no-grad 推理。
- `src/wifo_upa/kd_loss.py`：可微的 masked complex NMSE 与 `L_GT + lambda_kd * L_KD`。
- `src/wifo_upa/frequency_distillation.py`：Frequency-only B/C 训练器、公平对照和运行前检查。
- `scripts/evaluate_frequency_teacher.py`：1000 样本验证准入入口。
- `scripts/train_frequency_kd.py`：独立继续训练、验证选 best、历史和断点续训。
- `scripts/evaluate_frequency_kd.py`：Full/KD checkpoint 的四任务共同协议评测；最终测试需要显式 `--allow-test`。
- `tests/test_frequency_distillation.py`：损失、位置映射、教师 RNG 隔离、梯度、单 Batch、单 Epoch 和控制组测试。
- `tests/conftest.py`：将 backward、`train_epoch`、`optimizer.step` 测试标记为 `training_integration` 并默认跳过；只有 CUDA 可用、设置 `WIFO_CONFIRM_RENTED_GPU=1` 且传入 `--run-training-integration` 时才允许执行。

原有 Full UPA 网络、位置编码、UPA Relative Position Bias、参数共享、四种任务、参数量和旧训练/评测入口均未修改。原始 checkpoint 只读，优化器重新初始化；B/C 使用同一个 inference-only 初始化文件，因此仍具有相同初始模型和相同新优化器状态。

训练时先由 Full UPA 生成一次带噪输入及 Frequency mask，再将 `output["target"]` 与 `output["mask"]` 交给教师。教师适配器把 Full 的 `[T,K,Nh,Nv]` token 映射为官方 `[T,K,A]`，验证每个四天线 Patch 内掩码一致，并拒绝除“后一半频率”之外的掩码。双方输出都回到原始物理 CSI 网格后才计算损失。

已直接核对固定官方源码的 `freq_masking`：D4 有 8 个频率 Patch，`mask_ratio=0.5` 时通过确定性的 `arange`、索引分解、排序和 gather 保留 `k_idx < 4`、遮挡 `k_idx >= 4`，不进入 `random_masking`，也不使用 `torch.rand`；eval 模式关闭 dropout。HeterCSI token 按 `[T,K,A]` Patch 顺序展开，与适配器的 `token_mask.flatten(1)` 一致。返回掩码的逐元素相等检查是独立断言，不用来修改或掩盖掩码。

教师初始化继续使用独立 RNG 作用域；每次 `predict_frequency` 也都在 `try/finally` 中保存并恢复 Python、NumPy、Torch CPU 和全部可见 CUDA RNG 状态。因此即使教师实现消耗随机数，也不会改变学生后续 AWGN、Frequency/其他任务 Mask、Dropout 或 DataLoader 的全局随机序列。B/C 仍使用相同种子、学生初始化 checkpoint、全新且相同的优化器状态、逐 epoch DataLoader generator 种子和训练步数。

正式训练及 `--smoke-test` 都必须同时传入 `--confirm-rented-gpu` 和显式 `--device cuda:N`。缺少授权、使用 CPU/MPS、未指定 CUDA 序号、CUDA 不可用或设备序号无效时，入口会在读取 MAT、读取权重、构建模型和创建输出目录之前退出，不再自动回退 CPU。`--validate-only` 只读地检查参数、YAML/JSON 与普通路径，不打开 MAT 或 checkpoint，不构建模型，也不创建输出目录。

\[
L_{GT}=\operatorname{mean}_i\frac{\|H_{student,i}-H_{GT,i}\|^2_{\Omega_i}}{\|H_{GT,i}\|^2_{\Omega_i}+\epsilon},\qquad
L_{KD}=\operatorname{mean}_i\frac{\|H_{student,i}-H_{teacher,i}\|^2_{\Omega_i}}{\|H_{GT,i}\|^2_{\Omega_i}+\epsilon}.
\]

两项都只在被遮挡子载波计算，`epsilon=1e-12`。学生与教师接收相同的带噪输入，但 B/C 均以原始干净 CSI 为监督和归一化分母；四任务验证及 best checkpoint 选择也使用干净 CSI NMSE。B/C 均采用该可微逐样本 NMSE 形式；原始 Full 训练入口的 noisy-target masked MSE 保持不变。Checkpoint 仅以验证 Frequency NMSE 选 best，每轮同时记录 Temporal/Frequency/Random/Antenna，防止只优化总损失。当前训练记录协议为 `hetercsi-frequency-output-kd-v2`，旧 v1 断点不能误用于新监督口径。

## 历史开发阶段已完成的工程验收（非本轮新增）

以下是此前已经发生的真实 Full/HeterCSI 权重、两样本合成 D4 smoke 记录：

- 两个 checkpoint strict-load 成功，输出形状均为 `[2,16,32,4,8]`。
- 相同带噪输入和 token mask，隐藏输入扰动差为 0。
- preflight `L_GT=1.20653248`、`L_KD=0.29909950`、`L_total=1.23644245`，数值有限。
- 教师 eval/frozen 且梯度为空；学生梯度有限且非零。
- 单 Batch 前向/反向、单 Epoch 训练、`best.pt`/`last.pt`/`history.json` 保存及断点加载成功。
- B（`lambda_kd=0`）与 C（`lambda_kd=0.1`）首步 GT 都为 `1.201889157295227`，逐值完全一致。
- 新增 6 项测试全部通过，包括干净监督、教师带噪输入、四任务 clean-target 验证和连续训练/断点恢复逐参数一致。
- 在两个真实 D4 验证样本上，新增训练教师适配器与准入评测使用的官方 CandidateAdapter 输出逐元素完全一致，最大/平均 IQ 绝对差均为 0；记录为 `runs/hetercsi_frequency_kd/teacher-adapter-equivalence.json`。

这些合成结果只证明流程正确，不是性能实验。当前有效产物位于 `runs/hetercsi_frequency_kd/smoke-v2-lambda0.0/` 和 `smoke-v2-lambda0.1/`。开发早期 `smoke-lambda*` 使用 noisy-target v1，已被上述 clean-target v2 取代，不能用于性能或公平性结论。

项目 `tests/` 全量测试的历史结果为 257 passed、2 failed；当时新增 6 项蒸馏测试全部通过。两个失败可在未修改的旧代码中独立复现：`DATASET_SHAPES` 缺少 D19，以及旧 `pretrain.py` CPU 精确续训断言存在约 `1e-8` 的浮点差异。当时的修复和本轮 V1 均未修改这些旧文件或放宽旧断言。本轮没有重新运行这些测试。

## 复现命令

以下路径均相对仓库根目录。先将原始 9000 样本 D4 训练文件放到 `data/public/D4/X_train.mat`；不要用 `X_test.mat` 训练。以下是已执行实验的复现命令，要求数据、固定 checkpoint 和 CUDA 环境就绪。

教师准入（正式运行时已用等价固定协议生成当前报告）：

```bash
.venv/bin/python -u scripts/evaluate_frequency_teacher.py \
  --student-checkpoint runs/d4-full-base-seed17-backup/best-inference.pt \
  --teacher-assets runs/d4-public-candidates-deploy-v2/assets \
  --candidate-config configs/d4_public_candidates.json \
  --input data/public/D4/X_test.mat \
  --student-device cpu --teacher-device cuda \
  --output runs/hetercsi_frequency_kd/teacher-admission-validation-reproduced.json
```

以下命令复现 seed 17 的最终 B/C 设置，两组只有 `lambda_kd`、教师参数和输出目录不同；其他种子将 `--seed 17` 改为 42 或 73，并分别使用独立输出目录。命令只能在用户明确安排的租赁 GPU 服务器上执行，不支持 CPU/MPS 短程训练；`--smoke-test` 也受相同的 CUDA 授权保护。

```bash
# B：仅真实 CSI 继续训练
.venv/bin/python -u scripts/train_frequency_kd.py \
  --config configs/full_base_geometry.yaml \
  --student-init runs/d4-full-base-seed17-backup/best-inference.pt \
  --train-data data/public/D4/X_train.mat --val-data data/public/D4/X_test.mat \
  --output-dir runs/hetercsi_frequency_kd/seed17/lambda0.0 \
  --lambda-kd 0 --epochs 5 --batch-size 128 --eval-batch-size 128 \
  --lr 1e-5 --weight-decay 0.05 --warmup-epochs 0 --grad-clip 1.0 \
  --seed 17 --val-seed 10017 --precision tf32 --device cuda:0 \
  --confirm-rented-gpu

# C：真实 CSI + HeterCSI output KD，使用验证集选出的 lambda=0.5
.venv/bin/python -u scripts/train_frequency_kd.py \
  --config configs/full_base_geometry.yaml \
  --student-init runs/d4-full-base-seed17-backup/best-inference.pt \
  --train-data data/public/D4/X_train.mat --val-data data/public/D4/X_test.mat \
  --output-dir runs/hetercsi_frequency_kd/seed17/lambda0.5 \
  --lambda-kd 0.5 \
  --teacher-assets runs/d4-public-candidates-deploy-v2/assets \
  --teacher-checkpoint runs/d4-public-candidates-deploy-v2/assets/weights/heter_inference.pth \
  --admission-report docs/results/hetercsi-frequency-kd/teacher-admission-summary.json \
  --epochs 5 --batch-size 128 --eval-batch-size 128 \
  --lr 1e-5 --weight-decay 0.05 --warmup-epochs 0 --grad-clip 1.0 \
  --seed 17 --val-seed 10017 --precision tf32 --device cuda:0 \
  --confirm-rented-gpu
```

断点续训使用完全相同的命令并增加 `--resume`，总轮数不变。正式 KD 入口会核验准入报告的数据与初始化权重 SHA256，避免绕过教师准入。

验证集四任务评测（A/B/C 分别替换 checkpoint 与输出）：

```bash
.venv/bin/python -u scripts/evaluate_frequency_kd.py \
  --checkpoint runs/hetercsi_frequency_kd/seed17/lambda0.5/best.pt \
  --input data/public/D4/X_test.mat --split validation \
  --device cuda:0 --batch-size 2 \
  --output runs/hetercsi_frequency_kd/seed17/lambda0.5/validation-four-task.json
```

只有冻结最佳 `lambda_kd` 和 checkpoint 后，才把输入换成原始 `X_val.mat` 并使用 `--split test --allow-test`。最终报告应包含 A/B/C 的 Temporal、Frequency、Random、Antenna 四任务 clean-target NMSE，同时记录 noisy-target、参数量、训练/推理耗时、CUDA 峰值显存和最佳验证轮次。

本次已按相同协议比较 `{0.05,0.1,0.2,0.5}`，并复用相同设置和训练步数的 B；只用 seed 17 验证集选出 0.5 后，再完成三个种子的 B/C。最终测试没有参与权重选择。结果对应代码提交为 `814ecb3d5859b667b52a464d1ee2da34248a8092`。

## 正式实验结果与分析

### 公平性与选参协议

A 为原始 Full UPA，B 为仅真实 CSI 继续训练，C 为真实 CSI 加 HeterCSI output KD。B/C 使用完全相同的学生初始化 checkpoint、9000 个训练样本、5 epochs、batch size 128、每轮 71 次更新、学习率 `1e-5`、weight decay 0.05、TF32、优化器初始状态和随机种子。每个 seed 的 B/C preflight GT 逐值一致，教师保持 frozen/eval 且梯度为空，相同掩码和防泄漏检查均通过。三种子最佳 epoch 分别为 B：3/4/4，C：5/1/4；参数量均为 21,326,720。

训练集、验证集和最终测试集分别为 `X_train.mat` 9000、`X_test.mat` 1000、`X_val.mat` 2000 个样本。训练时以 `val_seed=10017` 的验证 Frequency clean-target NMSE 选择 best checkpoint。最终 A/B/C 对比使用 `d4-official-aligned-v2`：batch size 2、seed 17、20 dB AWGN、干净 CSI 目标，逐样本隐藏区域复数误差能量比在线性域取均值。B/C 表中为 seeds 17、42、73 的均值；样本标准差、每个 seed 的原始值和 noisy-target NMSE 均保存在结果摘要中。

### lambda 选择（仅 seed 17 验证集）

| lambda_kd | 最佳 epoch | best checkpoint 的验证 Frequency NMSE |
|---:|---:|---:|
| 0（B） | 3 | 0.0808869026 |
| 0.05 | 3 | 0.0803785200 |
| 0.1 | 3 | 0.0799468283 |
| 0.2 | 2 | 0.0792587675 |
| **0.5（C）** | **5** | **0.0779684700** |

因此在既定候选中选择 `lambda_kd=0.5`。这不是最终测试集调参结果，也不排除候选范围外存在更优权重。

### 统一验证集四任务结果（1000 样本）

| 模型 | Temporal | Frequency | Random | Antenna |
|---|---:|---:|---:|---:|
| A：Full UPA 原始 | 0.0260975014 | 0.0807336252 | 0.1150959304 | 0.1478747791 |
| B：继续训练，三种子均值 | 0.0261296130 | 0.0806345257 | 0.1153260864 | 0.1478904400 |
| C：KD，lambda=0.5，三种子均值 | 0.0261612806 | 0.0777307920 | 0.1148829810 | 0.1487391520 |

C 相对 B：Frequency 平均改善 3.6011%，Random 改善 0.3842%，Temporal 退化 0.1212%，Antenna 退化 0.5739%。三个 seed 的验证 Frequency 改善分别为 3.5545%、3.6729%、3.5759%。该表使用统一四任务评测协议，不与前面的教师准入单任务表混用。

### 最终测试四任务结果（2000 样本）

| 模型 | Temporal | Frequency | Random | Antenna |
|---|---:|---:|---:|---:|
| A：Full UPA 原始 | 0.0273518811 | 0.0866450781 | 0.1179747756 | 0.1429164472 |
| B：继续训练，三种子均值 | 0.0273899859 | 0.0865073306 | 0.1181623707 | 0.1428773465 |
| C：KD，lambda=0.5，三种子均值 | 0.0273883709 | **0.0836802582** | **0.1176572861** | 0.1436669528 |

C 相对 B 的平均变化为：Frequency 改善 **3.2680%**，Random 改善 **0.4274%**，Temporal 改善 **0.0059%**（基本持平），Antenna 退化 **0.5526%**。三个 seed 的最终测试 Frequency 改善分别为 3.2727%、3.2927%、3.2387%，方向一致。A 的四任务结果精确复现原始 Full UPA 历史值，B 本身几乎没有改善 Frequency，因此 C 的频域收益不能归因于额外训练本身。

### 开销与产物

| 项目 | A：原始 Full UPA | B：继续训练 | C：HeterCSI KD |
|---|---:|---:|---:|
| 参数量 | 21,326,720 | 21,326,720 | 21,326,720 |
| 三种子平均 5 轮训练耗时 | — | 342.1546 s | 353.5543 s |
| 峰值训练显存（allocated bytes） | — | 58,230,768,640 | 58,533,857,792 |
| 最终测试四任务推理耗时 | 48.2416 s | 48.2825 s（均值） | 48.3404 s（均值） |
| 峰值推理显存（allocated bytes） | 312,787,456 | 312,787,456 | 312,787,456 |

训练与评测硬件为 NVIDIA RTX PRO 6000 Blackwell Server Edition，详细 CUDA、驱动和软件版本见结果摘要。完整 checkpoint、history、日志和逐样本评测 JSON 保留在远端 `runs/hetercsi_frequency_kd/`，不上传 Git；可追踪摘要只保留聚合数值、逐 seed 标量、哈希、开销和环境信息。batch-128 四任务补充评测保留在远端 `runs/hetercsi_frequency_kd/evaluations/validation-b128/`，因固定 AWGN 与 batch 有关，不作为主对比；所有未进入首个 optimizer step 的无效依赖/NumPy 尝试均已排除。

### 结论与后续建议

HeterCSI 的频域教师优势在准入阶段已经成立，正式 B/C 对照进一步证明其 output-level 知识能改善学生 Frequency；教师准入的 53.7997% 优势与蒸馏后的 3.2680% 改善是不同结论，不能互相替代。UPA 几何感知能力大体保留，Temporal 基本持平且 Random 略有改善，但 Antenna 约 0.55% 的退化必须作为权衡记录。

下一步值得先开展小规模的 CA-KS 或 Hidden State 特征级蒸馏研究，并继续监控 Antenna；不建议在未验证特征级收益前直接扩展到完整 AL-PL。当前 V1 的模型骨干、UPA 几何编码、Relative Position Bias、Encoder-Decoder、参数共享和四任务定义均未改变。

兼容性限制：官方 HeterCSI 使用顶层 `models`/`util` 包，适配器要求与其他官方 baseline 分进程加载；Mac 上 Full UPA 的 MPS convolution 在本环境出现 NNPack dtype 错误，因此历史真实权重 smoke 使用 CPU。本次正式 CUDA 数值、显存与吞吐已经记录；迁移到其他 GPU 时仍应重新检查环境与数值。
