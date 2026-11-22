# 第二版：样本自适应时频门控 UPA 相对几何偏置实施计划

## 1. 目标与范围

在当前 `UPAMAE` 上实现样本自适应的时频门控，用可见 CSI 的特征统计调节二维 UPA 相对位置偏置。内容注意力、四维绝对位置编码、结构化掩码、MAE 解码器和重建损失保持现有设计。

本计划直接以第二版为交付目标，不以预先证明性能收益为前提。静态可学习衰减仅作为必要对照和工程调试基线。

本期不实现：3D-RoPE、动态硬/软注意力窗口、速度或多普勒标签输入、真实阵元间距输入、逐样本可变长度 mask layout、CSI-native tokenizer。

## 2. 数学契约

对样本 `b`、注意力头 `h`、query token `i` 和 key token `j`：

```text
dt(i,j) = |t_i - t_j|
dk(i,j) = |k_i - k_j|

gamma[b,h,i,j] = exp(
    -lambda_t[b,h] * dt(i,j)
    -lambda_f[b,h] * dk(i,j)
)

score[b,h,i,j] = qk[b,h,i,j] / sqrt(d_h)
               + gamma[b,h,i,j] * B_UPA[h,i,j]
```

其中 `B_UPA` 仍是当前的：

```text
B_UPA[h,i,j] = row_bias[h, clamp_delta_r(i,j)]
             + col_bias[h, clamp_delta_c(i,j)]
```

冻结以下语义：

- `t,k` 是时频 patch 坐标，不是原始采样点索引；V2 默认使用 patch 距离。
- `lambda_t/lambda_f` 非负，按样本和 head 变化。
- 同一时频位置满足 `dt=dk=0`、`gamma=1`，原始 UPA 偏置完整保留。
- `gamma` 只调制 `B_UPA`，不直接缩放 QK，也不保证最终注意力概率单调下降。
- 编码器和解码器使用同一个样本级可见 CSI 摘要，但分别生成适合各自 head 数的衰减参数。
- 当前相对偏置跨层共享，因此 V2 默认衰减参数也分别在同一编码器、同一解码器内跨层共享；不做逐层独立控制器。

## 3. 可见 CSI 摘要与信息泄漏约束

### 3.1 摘要来源

在 `UPAMAE.forward()` 中，顺序调整为：

1. 复数 CSI 转为实部/虚部通道并加入当前协议规定的 AWGN。
2. 完成 antenna-independent Conv2d embedding，得到未加 PE 的内容 token。
3. 生成 mask 和 `MaskLayout`。
4. 取 `visible_content_tokens = content_tokens[:, visible_ids, :]`。
5. 根据可见内容 token 计算样本摘要。
6. 再加 4D PE，并进入编码器；解码器复用第 5 步的摘要。

摘要不能使用原始完整 `H`、被遮挡 token、重建 target、decoder 输出或评估标签。

### 3.2 统计量

对每个样本独立计算可见 token 维度的均值和标准差：

```text
mu[b,d]    = mean_n(visible_content_tokens[b,n,d])
sigma[b,d] = sqrt(mean_n((visible_content_tokens[b,n,d] - mu[b,d])^2))
z_visible[b] = concat(mu[b], sigma[b])  # [B, 2*D]
```

约定：

- 标准差使用总体方差（`unbiased=False`），允许只有一个可见 token。
- 摘要和控制器内部使用 float32，避免 AMP 下方差和指数计算不稳定。
- 当前 batch-shared mask 保持不变，但统计维度必须是每个样本各自统计，不能跨 batch 汇总。
- 默认允许梯度通过摘要回传到 embedding；`detach` 仅保留为后续消融开关，不作为默认路径。

## 4. 模块设计

### 4.1 新增 `src/wifo_upa/gating.py`

建议拆成三个无循环依赖的模块。

#### `VisibleTokenSummary`

输入：可见内容 token `[B,N_vis,D]`。

输出：`z_visible [B,2D]`。

职责：只做样本内 mean/std 汇总，不包含 mask target 信息。

#### `CoherenceGateController`

结构：

```text
LayerNorm(2D)
Linear(2D, controller_hidden_dim)
GELU()
Linear(controller_hidden_dim, 2 * num_heads)
```

配置默认值：

```text
controller_hidden_dim = 64
lambda_init = 1e-4
```

输出：

```text
lambda_t [B,num_heads]
lambda_f [B,num_heads]
```

正数约束采用 `softplus`。最后一个 Linear 的 weight 初始化为零，bias 初始化为 `inverse_softplus(lambda_init)`，使训练开始时接近原始模型。`inverse_softplus` 使用稳定的数值实现，不对零直接计算 `log(expm1(0))`。

编码器、解码器分别有一个轻量输出头；可以共享 `VisibleTokenSummary`，但不要求共享最后的 `2*num_heads` 映射。默认分别实例化控制器，先保证接口清晰和 checkpoint 参数归属明确。

#### `TFDecayGate`

输入：

```text
query_coords [N,4]
key_coords   [M,4]
lambda_t     [B,H]
lambda_f     [B,H]
```

输出：`gamma [B,H,N,M]`。

实现要求：

- 由坐标即时计算 `dt/dk`，不持久缓存完整距离矩阵。
- 指数部分使用 float32，最终转为 attention logits 所需 dtype。
- `lambda` 非负，指数参数非正，避免上溢；下溢为零是允许的。
- 静态模式复用同一计算内核，只把 `lambda` 改为 `[2,H]` 的可学习参数并广播到 batch。

### 4.2 修改 `UPARelativePositionBias`

保留现有 `row_bias/col_bias`、clamp 规则和二维查表逻辑，增加可选 `gamma`：

```text
bias = row_bias[:, dr] + col_bias[:, dc]  # [H,N,M]
if gamma is not None:
    bias = gamma * bias.unsqueeze(0)       # [B,H,N,M]
```

无 gate 时必须保持原返回形状 `[H,N,M]`，以兼容旧测试、旧 checkpoint 和 baseline 路径。

### 4.3 修改 `GeometryAwareAttention`

`forward()` 增加可选门控参数或由 `GeometryAwareBlock` 传入已经计算的 `gamma`。

要求：

- QKV projection 和 QK 计算完全不变。
- 同时兼容 `[H,N,M]` 和 `[B,H,N,M]` bias。
- 静态 gate 尽量广播，避免无意义复制 batch 维。
- 动态 gate 不拼接进 Q/K/V，不改变 head_dim。

### 4.4 修改 `GeometryAwareBlock`

`forward(x, query_coords, key_coords=None, gamma=None)` 将 gate 传给 attention。FFN、LayerNorm、dropout 和残差路径不变。

### 4.5 修改 `UPAMAE`

新增：

- 可见 token 摘要器；
- 编码器 gate 控制器及静态参数（按模式创建）；
- 解码器 gate 控制器及静态参数（按模式创建）；
- 编码器可见坐标上的 `gamma_visible [B,H,N_vis,N_vis]`；
- 解码器完整坐标上的 `gamma_full [B,H_dec,L,L]`。

同一样本的编码器和解码器摘要必须一致。解码器即使包含 masked token，也只能使用编码器可见 token 得到的衰减参数。

`mode="none"` 时不创建控制器，也不计算 gamma，完整走原始路径。

## 5. 配置与兼容性

`ModelConfig` 增加：

```yaml
tf_gate_mode: none       # none | static | adaptive
tf_gate_hidden_dim: 64
tf_gate_lambda_init: 0.0001
tf_gate_detach_summary: false
tf_gate_distance_mode: patch  # V2 固定 patch；保留字段用于显式校验
```

校验规则：

- `tf_gate_mode` 必须属于 `none/static/adaptive`。
- `none` 模式忽略控制器构建，旧配置无需修改。
- `static/adaptive` 要求 hidden dim 为正、init 有限且非负。
- `detach_summary` 必须是布尔值。
- V2 只接受 `distance_mode=patch`，不静默换成物理时间或 Hz。

新增独立配置：

- `configs/adaptive_tf_gate.yaml`：Full + adaptive gate。
- `configs/static_tf_gate.yaml`：Full + static gate，仅作对照。

旧模型 checkpoint：默认 `none`，严格保持原参数集合。

旧 checkpoint  warm start 到 adaptive：加载所有旧权重，新增控制器按初始化填充；加载报告必须明确列出新增 keys，不能悄悄忽略其他缺失或多余参数。

新 checkpoint 沿用现有原子保存、optimizer/scheduler/scaler/RNG/history 协议，并保存完整 gate 配置。

## 6. 计算与显存约束

动态 gate 的形状为 `[B,H,N,M]`，参数量小不等于运行开销可忽略。

实施时遵守：

- 不在模块属性中长期缓存 `gamma`、完整距离矩阵或完整 bias。
- 每次 forward 只保留当前层需要的临时张量；偏置跨层共享不等于缓存完整 `[B,H,L,L]` 到所有层。
- 编码器只对可见 token 计算 `[B,H,N_vis,N_vis]`。
- 解码器按层计算并使用 `[B,H_dec,L,L]`，优先融合 `gamma * B_UPA + logits`，减少额外套张量驻留。
- 先保证正确性，再做融合优化；优化前后用逐元素测试验证一致性。
- FLOPs 估计增加控制器、距离差、乘法、指数和 bias modulation；同时记录实际峰值 CUDA 内存和推理时间，不能只报告参数增量。

默认记录 controller 参数、gate 参数、总参数量、分析 FLOPs、峰值显存和 batch latency。

## 7. 日志与诊断

训练/验证 history 增加轻量聚合值，不保存完整注意力矩阵：

- 每个任务、encoder/decoder 的 `lambda_t/lambda_f` mean/std/min/max。
- 可选保存每个 head 的均值，默认不逐 step 保存大型直方图。
- `visible_token_count`、mask type、mask ratio、spatial type。
- controller 前向耗时和 gate 相关峰值显存（ profiling 运行时开启）。
- NaN/Inf、零可见 token、非有限 lambda 必须直接报错，不静默修复。

诊断信息用于复现和分析，不作为本期实现能否交付的性能门槛。

## 8. 测试计划

### 8.1 数学单元测试

新增 `tests/test_tf_gating.py`：

- `dt=dk=0` 时 `gamma=1`。
- 非负 lambda 下，沿时间或频率距离增大时 gamma 不增大。
- `lambda=0` 时结果严格等于当前 `B_UPA`。
- 正偏置向零收缩，负偏置也向零收缩；验证没有错误宣称 softmax 概率必然下降。
- 自注意力下距离矩阵和 gamma 对称。
- static 输出 broadcast 正确，adaptive 输出为 `[B,H,N,M]`。
- encoder/decoder head 数不同时形状仍正确。
- `N_vis=1`、长短序列、CPU 浮点类型和 AMP 可用路径均无 NaN/Inf。
- lambda、gamma、controller 和 UPA bias 均有有限梯度。

### 8.2 可见信息与样本独立性测试

- 两个样本只改变 masked CSI 值、保持可见 CSI 和坐标不变时，z/lambda/gamma 完全一致。
- 修改一个样本不影响同 batch 其他样本的 lambda。
- 不同可见 CSI 能产生不同 lambda，验证控制器不是固定常数。
- decoder 使用与 encoder 相同的样本摘要，不读取 decoder target。
- `none/static/adaptive` 三种模式均不改动 QK projection 参数。

### 8.3 模型回归测试

修改 `tests/test_attention.py`、`tests/test_model.py`、`tests/test_train_loop.py`：

- `tf_gate_mode=none` 与上传基线的 attention/model 输出保持一致。
- C 和 Full 配置均可完成 random/temporal/frequency forward-backward。
- Full 额外完成 antenna/row/column/block 空间任务。
- D1–D19 已注册形状均做 shape smoke；D19 缺失问题作为上传基线的独立已知问题记录，不混入本功能静默修改。
- checkpoint save/resume 包含 controller 状态，连续训练与断点续训按现有容差协议比较。
- 旧 checkpoint 加载、新配置 warm start、错误 key 报告均有测试。
- `ModelConfig` 对非法 mode、hidden dim、init 和 detach 类型报错。

### 8.4 当前基线测试状态

上传提交 `e94b9bc` 的项目测试为 `251 passed, 2 failed`：

1. 断点续训 best score 精确相等断言存在约 `1.4e-8` 浮点差异。
2. 数据注册表缺少 D19。

第二版开发时必须保证新增测试全部通过，且除上述已登记项外不新增回归；若单独修复这两项，应使用独立提交，避免与 gate 实现混合归因。

## 9. 训练与对照矩阵

性能是否提升不作为代码交付前置条件，但实现完成后按以下矩阵运行，保证结果可解释。

| 组 | UPA 结构 | 空间预训练 | TF gate | 目的 |
|---|---|---|---|---|
| C-none | 4D PE + UPA bias | 无 | 无 | 当前结构基线 |
| C-static | 4D PE + UPA bias | 无 | 静态 | 隔离共享衰减 |
| C-adaptive | 4D PE + UPA bias | 无 | 样本自适应 | 隔离动态控制器 |
| Full-none | 完整 UPA | 有 | 无 | 当前完整模型 |
| Full-static | 完整 UPA | 有 | 静态 | 检验与空间预训练组合 |
| Full-adaptive | 完整 UPA | 有 | 样本自适应 | 第二版目标模型 |

补充对照：

- 直接在 logits 上加独立 TF bias，区分“调制 UPA 偏置”和“额外时频先验”。
- adaptive + detached summary，判断控制器梯度路径的影响。
- head-shared lambda，判断每头动态调节的贡献。
- 可选 normalized patch distance，仅作为后续尺度泛化消融，不替代 V2 默认契约。

所有对照固定数据划分、噪声、任务调度、epoch、batch、优化器、随机种子和评估脚本。至少三个随机种子，报告均值和标准差。

## 10. 分阶段执行

### M0：冻结基线

- 记录上传 commit、环境、配置和两项已知测试问题。
- 固定 none 模式 golden tensors，供后续回归。
- 新增第二版配置骨架和文档，不改变旧配置默认行为。

### M1：静态计算内核

- 实现 `TFDecayGate`、static lambda 和 bias/attention 接口。
- 完成数学、形状、梯度和 none 等价测试。
- 验证 static 是 adaptive 的特例。

### M2：可见摘要与动态控制器

- 实现 mean/std 摘要、MLP、正数约束和初始化。
- 完成样本独立、masked-target 不泄漏、单可见 token 和 AMP 测试。

### M3：编码器/解码器集成

- 接入 UPAMAE、配置、checkpoint 和 warm start。
- 完成 C/Full 全任务 forward-backward 与 D1–D19 shape harness。
- 旧配置和 WiFo-like baseline 不走新路径。

### M4：训练可观测性与开销统计

- 增加 lambda 日志、参数量/FLOPs、显存和延迟记录。
- 检查动态大张量的生命周期，必要时做融合优化并重新跑等价测试。

### M5：运行矩阵与交付

- 先运行小样本 overfit/smoke，再运行 D4 pilot。
- 按现有正式协议运行多数据集、多种子和零样本评估。
- 输出配置、checkpoint、history、lambda 摘要、NMSE、效率和已知限制。
- 更新 `docs/model-spec.md`、`docs/tensor-contract.md` 和实验结果文档。

## 11. 工程验收标准

本期交付只要求实现完整、可训练、可复现，不把 NMSE 改善设为验收条件：

- 公式、坐标、样本/head/batch 维度与本计划一致。
- 无 masked target 信息泄漏。
- none 模式保持旧模型行为，旧配置可直接运行。
- static/adaptive 均可完成所有适用任务的训练和评估。
- checkpoint 可保存、恢复和从旧模型 warm start。
- 新增测试全部通过，无未登记的新回归。
- 日志包含 gate 配置、lambda 摘要、参数和效率指标。
- 完整训练矩阵可通过配置复现，不依赖手工改代码。

## 12. 预计改动文件

新增：

- `src/wifo_upa/gating.py`
- `tests/test_tf_gating.py`
- `configs/adaptive_tf_gate.yaml`
- `configs/static_tf_gate.yaml`

修改：

- `src/wifo_upa/attention.py`
- `src/wifo_upa/model.py`
- `src/wifo_upa/config.py`
- `src/wifo_upa/evaluate.py`
- `src/wifo_upa/train.py`（仅在日志接入需要时）
- `tests/test_attention.py`
- `tests/test_model.py`
- `tests/test_train_loop.py`
- `docs/model-spec.md`
- `docs/tensor-contract.md`

明确不修改 `WiFoLikeBaseline` 的注意力结构；它继续作为原始对照。
