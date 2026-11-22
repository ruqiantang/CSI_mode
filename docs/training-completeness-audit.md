# 当前训练完整性、梯度累积与 20 dB 协议

## 1. 结论

**有真正的训练循环，也有完整 Base 规模的配置；但不能说已经完成或验证了完整论文协议训练。**

- `scripts/pretrain.py` 确实执行 forward、backward、AdamW、scheduler 和 checkpoint，不是仅推理脚本。
- 正式配置为 `configs/wifo_base_paper.yaml` 与 `configs/full_base_geometry.yaml`，不是 `small`、`pilot` 或 `debug`。
- `pretrain.py` 默认 200 epochs、warmup 5、batch 128、sequential、TF32；`--samples-per-dataset` 默认 `None`，没有默认截成前几十个样本。
- 但只会训练实际传入的 `--data`；只传 D4 仍然只是 D4。正式配置的文件名不能保证数据、训练量和评估全部合规。
- 本机尚未下载全量训练数据，未执行正式 GPU 训练，也没有完成两个模型各三个 seed 的六次实验。
- 用户本次指定的 **D4 单次完整训练** 已有专用入口 `scripts/d4_full_run.py` 和 `docs/d4-full-training-runbook.md`：Full Base、200 轮、9000 training / 1000 held-out validation / 2000 inference、20 dB、seed17。默认物理 batch128，不启用梯度累积；不自动扩大到六次主实验。

特别注意：**`Full` 是结构变体名称，不代表全量训练。** `configs/full.yaml` 仍是宽度 256 的
Small 规模；正式 Full Base 必须使用 `configs/full_base_geometry.yaml`，不能只看文件名有 `full`。

## 2. 梯度累积：已支持，但 D4 默认不启用

**物理 batch128 能稳定容纳 forward/backward/optimizer，就不需要梯度累积。**
用户本次 D4 计划采用 `--batch-size 128 --grad-accum-steps 1`；1 表示每批更新，不跨 batch 累积。
Full 四任务仍是同一批数据上的多任务梯度平均，不会把物理 batch128 变成512。

- `Trainer` 和 `pretrain.py` 已增加可选累积；仅当容量实测不足且决定使用小 batch 时，才显式启用，例如16×8=128。
- 每个累积窗口清零一次，逐任务即时反向，按 `microbatch_samples/window_samples/n_tasks` 加权；每窗口裁剪和更新一次。
- 短尾窗口保留全部样本；9000 个 D4 样本每轮71次更新，最后40个，不静默 drop_last。
- scheduler 按实际 optimizer update 计数，AMP overflow 跳过更新时不推进。
- 已有确定性大 batch 对照、尾批、更新计数及 CPU 中断/恢复测试；CUDA 容量和速度尚未验证。
- 仍没有 DDP，多张 GPU 不会自动扩大有效 batch。
- 噪声功率和共享 mask 按实际 forward batch 生成，小 batch 累积不保证与物理128的随机轨迹逐步一致。

## 3. 之前 D4 到底缩减了什么

依据仓库历史记录 `docs/d4-trial-results.md`、`docs/wifo-vs-full-ablation.md`，
2026-09-27 的 D4 GPU 试跑如下；这些是记录审计，不是本次重新运行得到的结果。

| 项目 | 旧 D4 GPU 试跑 | 当前正式协议目标 |
| --- | --- | --- |
| 模型宽度 | Small，encoder/decoder 256 | Base，encoder/decoder 512 |
| 深度 | encoder 6 / decoder 4 | 同为 6 / 4，并非旧 Small 只有一层 |
| Full 参数量 | 5,355,136 | 21,326,720（本地实例化计数） |
| 训练数据 | D4 的 9,000 个训练样本 | D1–D16，每集 train+validation 共 10,000，总计 160,000 |
| Epochs | 20 | 200 |
| Warmup | 3 epochs | 5 epochs |
| Batch | 物理/有效 16，无跨 batch 累积 | 有效 128 |
| 任务 | `sample`，每 batch 随机一个任务 | `sequential`，每 batch 跑全部可用任务 |
| 精度 | AMP fp16，decoder 保持 FP32 | 主结果 TF32 |
| Seeds | 17 一个 | 每个模型 17/18/19 三个 |
| Full 空间任务 | antenna/row/column/block 混合 | 仅 antenna，ratio 0.25 |

因此，旧 D4 **不是假训练，也不是这次所需的全协议训练**：数据域、模型宽度、训练轮数、
有效 batch、每步任务覆盖及重复种子均有缩减。那次 D4 GPU 记录使用全部 9,000 个 D4
training 样本，不能把它与只用 512 个样本的早期 CPU pilot 混为一谈。

另一个更小的历史 D4→D17 CPU pilot，见 `docs/formal-pilot.md`：模型宽度 128、
D4 训练 512 / 验证 32 / D17 测试 64、2 epochs、batch 2、seed 17。

旧文档还把 `X_val.mat` 的 2,000 个样本称为 validation、`X_test.mat` 的 1,000 个样本称为 test。
后续审计确认二者应按冻结协议分别解释为 inference 和 validation。因此旧结果不能直接作为
当前正式 inference 协议的结果；历史表中与论文数值接近，也不证明已完成公平复现。

## 4. 本次补齐的 20 dB 行为

官方依据：`liuboxun/WiFo`（现 `PKU-PCNI/WiFo`）固定提交
`a0889e124aeb9dcc423fc37e6796f77c7c4f7f24` 的 `src/model.py::forward()`
和 `src/train.py::Sample()`。前者把同一份带噪数据传给 encoder 与 loss，后者使用模型返回的 target 计算 NMSE。

- WiFo-like 与 Full 都在 model forward 内、patch embedding 之前注入噪声，训练与 eval 都执行。
- 在实部/虚部表示上，`noise_power = mean(signal ** 2) * 0.01`，功率覆盖整个实际 batch；不按单样本单独缩放。
- 输入、masked MSE 的监督目标和评估 NMSE 使用**同一次采样得到的带噪 CSI**，不是输入与 target 各自再加一次噪声，也不是默认改成干净目标的去噪任务。
- `output["target"]` 返回该次前向对应的复数目标；外部原始输入不被原地修改。自行调用指标时也应传这个 target，而不是原始 `H`。
- 不追加标准化；float16/bfloat16 下噪声功率在 float32 中计算，避免直接平方溢出。
- `ModelConfig.noise_snr_db` 默认 `20.0`，两个正式 YAML 也显式写入；`null` 仅用于明确的无噪声对照/历史复现，不是正式协议。
- checkpoint 保存 SNR；续训及 checkpoint 评估发现配置不一致会报错。缺少该字段的本仓库旧 checkpoint 按无噪声处理，需显式 `noise_snr_db: null`，不能静默混入新实验。
- `evaluate_checkpoint.py --seed` 默认 17，记录 seed、SNR、实际样本数和 batch size。同 seed、相同批次与执行路径可重放本机测试中的噪声/掩码；不承诺跨设备位级一致。

这里对齐的是官方**噪声口径**，不等于已经完成整个官方模型与训练/评估协议的逐项复现。

## 5. 仍不能称为完成了完整论文正式实验的原因

1. **数据覆盖尚未验收**：必须接入 32 个预训练文件，D1–D16 各自的 `X_train.mat` 与 `X_test.mat`；不能混入 inference 的 `X_val.mat`。还须确认文件格式能被当前 HDF5 预训练 loader 读取。
2. **容量仍须实测**：Full Base 的物理 batch128 显存/速度须到租机上验证；可选累积已实现，不默认启用或自动降档。
3. **论文评估数据口径待确认**：MAT 评估已默认全量，指标已改为逐样本 NMSE、跨 batch 按样本数平均。D17/D18 公开文件的1000样本与论文2000 inference 的关系仍待确认；它们不属于此次单 D4 任务。
4. **CUDA 续训尚未实测**：checkpoint 已原子保存模型、optimizer、scheduler、SNR、Python/NumPy/CPU/CUDA RNG 和 GradScaler，检查调度/配置一致性；CPU 断点测试通过，但不能据此保证跨设备位级复现。
5. **基线身份必须写清**：当前 `WiFoLikeBaseline` 是独立重实现，Base 规模完整，但并未直接调用官方训练代码或加载官方权重；不能仅凭 `wifo_base_paper.yaml` 名称称为原论文逐项精确复现。

另外，当前冻结协议明确忽略 D19；若“完整”指原论文全部 D1–D19 范围，这本身也是范围差异。

下一步先验收真实 D4 数据并测试 Full Base 的物理 batch128，再启动本次200轮单次训练；
不缩成 Small、20轮或8个评估样本。完成单D4完整训练仍不等于完成上述多数据集论文实验。
本次执行门槛见 `docs/d4-full-training-runbook.md`，多数据集后续计划见 `docs/gpu-rental-readiness.md`。
