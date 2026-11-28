# HeterCSI 到 Full UPA 的频域输出知识蒸馏

更新日期：2026-11-28。本文记录 Frequency output-level KD 的历史开发验收和本轮 V1 工程修复，不修改原始 baseline 结果。

> 执行约束：当前仅交付代码与工程准备。禁止在当前电脑启动任何训练入口、Epoch、真实模型反向传播、真实模型推理或 GPU Preflight，也不自动下载数据集或模型权重。本文所有训练、教师准入和四任务评测命令仅供后续在租赁 GPU 服务器上经用户明确安排后执行，不得在本机直接运行。

本轮 V1 只进行了代码修改和静态检查：没有执行任何新的训练、Epoch、反向传播、真实模型推理、教师准入重跑、GPU Preflight 或 pytest。下文的反向传播、单 Epoch 和 Checkpoint Resume 结果均为此前开发阶段已经发生的历史事实，不是本轮新增实验。

## 当前结论

教师准入已通过，但正式 B/C 继续训练尚未运行：当前工作区没有原始 D4 `X_train.mat`，不能用验证集训练，也不能用 HeterCSI 发布的另一份 D4 实现代替。因而目前不能回答蒸馏是否改善 Frequency、最佳 `lambda_kd`、是否损害几何任务，也不能据此建议开始特征级蒸馏。

在同一 1000 样本正式验证协议下，20 dB 加噪输入、干净 CSI 目标、只在后 16 个子载波计算 NMSE：

| 模型 | Frequency NMSE | NMSE(dB) | 推理耗时 |
|---|---:|---:|---:|
| Full UPA 原始 best，epoch 195 | 0.08087480 | -10.9222 | 172.51 s，CPU |
| HeterCSI 公开 checkpoint-149 | 0.03736436 | -14.2760 | 24.87 s，Apple MPS |

HeterCSI 相对 Full UPA 的验证 Frequency NMSE 低 53.7997%。两模型使用完全相同的样本、逐点噪声和频率掩码，HeterCSI 隐藏真值扰动最大输出差为 0。完整记录：`runs/hetercsi_frequency_kd/teacher-admission-validation.json`；不含逐样本数组的可追踪摘要为 `docs/results/hetercsi-frequency-kd/teacher-admission-summary.json`。耗时只反映历史 Mac 异构设备运行，不作为 GPU 推理基准。这些数值只说明教师准入，不是蒸馏效果。

租赁 GPU 服务器部署时默认使用 Git 追踪摘要作为 `--admission-report`，不依赖摘要中 `source_report` 指向的历史文件。原始完整 JSON 可继续只保留在本地 `runs/`，无需上传逐样本大 JSON 或模型权重；摘要记录的数值与哈希保持不变。正式入口会分别计算实际验证集、学生初始化和教师权重 SHA256，教师权重还需同时匹配候选配置，任一不一致均拒绝训练。`--validate-only` 只检查报告结构与准入条件，不计算这些大型文件哈希。

本次教师是已固定 SHA256 的官方公开 `bucket40 checkpoint-149`（配置记录为 200 epochs），203 个模型张量 strict-load 成功；公开包没有用于核验原始完整训练 checkpoint 的哈希，因此结论只归属于该固定公开权重，不声称它与论文最终权重完全等价。

历史 2000 样本最终测试中的 0.08664508（Full）和 0.04057799（HeterCSI）没有用于准入、选权重或调参。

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

以下路径均相对仓库根目录。先将原始 9000 样本 D4 训练文件放到 `data/public/D4/X_train.mat`；不要用 `X_test.mat` 训练。当前该文件缺失，因此 B/C 命令是数据与 CUDA 环境就绪后的直接运行命令。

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

第一轮单种子可行性实验，B/C 只有 `lambda_kd`、教师参数和输出目录不同。以下命令只能在用户明确安排的租赁 GPU 服务器上执行，不支持 CPU/MPS 短程训练；`--smoke-test` 也受相同的 CUDA 授权保护。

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

# C：真实 CSI + HeterCSI output KD，先做 lambda=0.1 短程实验
.venv/bin/python -u scripts/train_frequency_kd.py \
  --config configs/full_base_geometry.yaml \
  --student-init runs/d4-full-base-seed17-backup/best-inference.pt \
  --train-data data/public/D4/X_train.mat --val-data data/public/D4/X_test.mat \
  --output-dir runs/hetercsi_frequency_kd/seed17/lambda0.1 \
  --lambda-kd 0.1 \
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
  --checkpoint runs/hetercsi_frequency_kd/seed17/lambda0.1/best.pt \
  --input data/public/D4/X_test.mat --split validation \
  --device cuda:0 --batch-size 2 \
  --output runs/hetercsi_frequency_kd/seed17/lambda0.1/validation-four-task.json
```

只有冻结最佳 `lambda_kd` 和 checkpoint 后，才把输入换成原始 `X_val.mat` 并使用 `--split test --allow-test`。最终报告应包含 A/B/C 的 Temporal、Frequency、Random、Antenna 四任务 clean-target NMSE，同时记录 noisy-target、参数量、训练/推理耗时、CUDA 峰值显存和最佳验证轮次。

若 0.1 短程实验正常且值得继续，再按相同协议比较 `{0.05,0.1,0.2,0.5}`；每组都必须配同训练步数的 B，或在完全相同设置下复用同一个 B。第一轮一个种子有提升后再做三个种子，不能通过最终测试挑选权重。

## 实验结果与分析状态

| 模型 | Temporal | Frequency | Random | Antenna |
|---|---:|---:|---:|---:|
| Full UPA 原始，最终测试历史值 | 0.02735188 | 0.08664508 | 0.11797478 | 0.14291645 |
| Full UPA 继续训练 B | 待正式训练 | 待正式训练 | 待正式训练 | 待正式训练 |
| Full UPA + HeterCSI KD C | 待正式训练 | 待正式训练 | 待正式训练 | 待正式训练 |

当前只能确认 HeterCSI 在相同验证协议下具有更强频域预测，具备教师条件；不能把这个优势直接等同于“蒸馏已经提供有效增益”。CA-KS、Hidden State、Attention 和 AL-PL 暂不实现。先完成 B/C 公平实验并检查 Temporal/Antenna 退化，再决定是否值得做特征级蒸馏。

兼容性限制：官方 HeterCSI 使用顶层 `models`/`util` 包，适配器要求与其他官方 baseline 分进程加载；Mac 上 Full UPA 的 MPS convolution 在本环境出现 NNPack dtype 错误，因此真实权重 smoke 使用 CPU。正式 CUDA 数值、显存与吞吐仍需在目标 GPU 上记录。
