# WiFo / WiFo-2 官方权重 D4 对比准备

准备日期：2026-11-06。首轮完整 CUDA 检查点评测于同日 14:19（北京时间）完成；没有启动新的预训练或微调。

## 结论与边界

- 可以将现有 **4×8 二维 UPA Base**、官方 **WiFo-Base**、官方 **WiFo-2 Base-Dense** 放到同一份 D4 数据上评测。
- 下载权重后直接评测属于推理，不需要先重新训练 200 轮。先保存未经 D4 额外微调的结果，再讨论微调。
- 当前固定版本的 WiFo-2 README 明确说明只公开推理代码，不包含训练代码。因此，**官方权重评测就绪不等于 WiFo-2 官方完整预训练复现就绪**。
- 本次不改动现有 D4 训练代码、原始检查点、测试结果或原训练环境。服务端准备目录独立于原实验。
- 准备阶段已跑通 8 条真实验证样本，仅用于检查管线。开卡后的独立 2000 条最终测试已经完成，结果见文末；不将小样本检查当作最终结果。

## 固定资产

完整下载地址、版本、字节数和 SHA256 记录在 `configs/official_baselines.json`。来源为作者 GitHub README 指向的 Hugging Face 仓库，而非第三方转载。

| 模型 | 官方源代码 | 官方权重 | 已实例化参数量 |
| --- | --- | --- | ---: |
| 我们的二维 UPA Base | 原 D4 完整训练源代码快照 | best epoch 195，训练完成 200 epochs | 21,326,720 |
| WiFo-Base | `PKU-PCNI/WiFo`，提交 `313cc09f5576bf4c49c931cd99abb0ac5082d7e1` | `liuboxun/WiFo` 的 `wifo_base.pkl` | 21,512,832 |
| WiFo-2 Base-Dense | `PKU-PCNI/WiFo-2`，提交 `f9a9368cffb05f66716404960b89b4bcf90db7e9` | `pku-pcni-lab/WiFo-2` 的 `Base-dense/model_best.pkl` | 16,462,336 |

三者均为宽度 512、encoder 6 层、decoder 4 层、8 heads；WiFo-2 Base-Dense 使用官方 `size=basepro1, MoE=False`，MLP ratio 为 1，另外两者为 2。**同叫 Base 不代表参数量相同。** 参数量包含公开模型实例中注册的辅助参数，并不等于每次前向实际使用的参数数目。

本地资产：

```text
runs/baseline-assets/vendor/WiFo/
runs/baseline-assets/vendor/WiFo-2/
runs/baseline-assets/weights/wifo_base.pkl
runs/baseline-assets/weights/wifo2_base_dense.pkl
runs/baseline-assets/prepared.json
runs/baseline-assets/venv/
```

### 加载审计

全部检查点采用 `torch.load(..., weights_only=True)`，不使用不安全反序列化回退。

WiFo 的官方权重比公开推理类多出四个未被公开前向调用的 `decoder_pred_dual` 张量，共 82,176 个元素。官方入口使用 `strict=False`；本适配器只允许这四个**名称及形状均已核实**的辅助张量，随后对公开模型所需的全部参数进行 `strict=True` 加载。任何其他多余、缺失或形状错误都报错。原始下载文件保持完整且不修改，排除清单写入结果 JSON。

WiFo-2 权重与所选 Base-Dense 类全部严格匹配，不排除张量。没有通过删层、减宽、随机初始化缺失主干来凑出可运行模型。

## 数据与指标协议

协议名：`d4-official-aligned-v2`。

1. 数据依旧是 D4：`T=16, antennas=32, F=32`，我们仍按 `4×8` 二维 UPA 处理。官方模型按原代码接收展平的 32 根天线，不冒充二维 UPA 架构。
2. 本地冒烟数据为原训练验证文件 `X_test.mat` 的样本 0–7，导出到 `data/d4-comparison/validation-smoke.npz`；最终测试文件是 **`X_val.mat`，共 2000 条**。沿用原实验命名，不按英文文件名猜测划分。
3. 同一评测内三个模型使用完全相同的输入、20 dB AWGN 和物理遮挡。噪声在 CPU 上以 seed 17 生成，按固定评测 batch 的 I/Q 平均功率缩放；每个模型的完整输入/遮挡指纹必须一致。
4. **固定 batch size 2**。当前噪声和随机遮挡以 batch 为单位定义，改变 batch size 会改变实验输入，不应混用不同 batch 的分数。
5. 原 WiFo 以加噪 CSI 为目标；WiFo-2 以干净 CSI 为目标。因此同时输出 `nmse_noisy_target` 和 `nmse_clean_target`，对比时必须取同一列。禁止再叠加模型内部噪声。
6. NMSE 先逐样本计算被遮挡位置上的误差功率/目标功率，再求均值。若转换 dB，应对该均值计算 `10*log10(NMSE)`，而不是混用逐样本 dB 平均。
7. 使用 FP32，关闭 TF32；记录代码/配置/权重/数据哈希、设备、参数量、每样本分数与完成状态。
8. 官方权重的预训练数据及训练预算与 D4 单数据集训练不同。此对比是**已训练检查点的统一测试**，不是等训练预算的纯架构消融，也不能把可能参与官方预训练的 D4 宣称为未见数据零样本测试。

### 四个任务不能直接混用旧分数

我们的 patch 为每根天线上的 4×4 时间/频率块，D4 共 1024 tokens；两份官方模型使用 4×4×4 时间/天线/频率块，共 256 tokens。

| 任务 | 本次共同物理遮挡 | 结论用途 |
| --- | --- | --- |
| `temporal` | 后 50% 时间，前 8 个时刻预测后 8 个 | 主对比 |
| `frequency` | 后 50% 频率，前 16 个频点预测后 16 个 | 主对比 |
| `random_block` | 256 个官方大小块遮挡 218 个，实际 85.15625%；UPA 对应 872/1024 tokens | 对齐后的块重建补充比较 |
| `spatial_group` | 8 个连续四天线组中遮挡 2 组，即 8/32 天线 | 探索性空间遮挡，不能冒充官方论文空间基准 |

原 UPA 随机遮挡为 870/1024 tokens，空间遮挡为独立抽取天线。本次分组遮挡与它们不同，必须让 UPA 重新跑同一协议，不能直接搬用旧分数。

Random 论文口径复核：WiFo `arXiv:2412.08908v2` 第 3.2 节定义的是从全部 **3D patch tokens** 中随机遮挡，第 4.2.1 节设置 patch 为 `(4,4,4)`、比例为 85%。因此本次四天线宽度的**局部时频块**与论文 patch 定义一致，不是随机抽取四根完整天线后在所有时频位置遮掉。正文表 4、表 5 分别报告时间、频率预测；表 6 的 `w/o random-masked reconstruction` 是移除预训练任务的消融，其指标仍是时间/频率预测。本文没有从论文摘取 D4 random NMSE，本次 random 数值全部来自额外实测。

本次 random **采样器不与官方原生逐样本采样完全相同**：官方 `src/mask_strategy.py::random_masking` 使用 `torch.rand(N, L)`，每个样本单独随机；本适配器的 `make_common_mask` / `forced_random_mask` 为兼容现有 UPA 的 batch-shared layout，让同一 batch 两个样本共用掩码，同时在三个模型间复用完全相同的掩码。单样本的块大小、随机抽取规则和遮挡数量对齐，但 batch 内的掩码相关性不同。CPU 最小核验确认两者均遮挡 218/256 个块，官方 seed 17 的两个样本掩码不同，本次两个样本掩码相同。

因此 `random_block` 只能称为**统一物理遮挡下的补充对比**，不能标为严格的官方 random 采样复现。`--native-check` 的通过只证明固定同一掩码后适配输出与完整原生前向一致，不能证明掩码生成过程未经修改。批内共享对分数的影响尚未单独测量，不把它直接认定为全部差距的原因。

WiFo-2 发布入口的任务是 `random/temporal/fre/CE`，并不提供可直接使用的 `antenna` 任务；模型文件虽残留 antenna 分支，但其任务注册表不支持该入口。两份权重的 `spatial_group` 都经原生 random 分支施加明确记录的组遮挡；没有私自补任务 ID 或声称复现官方空间任务。**空间组遮挡分数异常高时，应首先视为这一扩展任务的表现，不能由此推断论文原任务表现。**

WiFo-2 发布入口的 temporal/fre 默认遮挡比例为 25%；本次为了和现有 D4 实验对齐使用 50%，不是直接复现其默认基准。

### 原生前向一致性

temporal/fre 保留各官方实现原生的遮挡、恢复与位置索引规则。不能仅因为物理遮挡相同，就将这两种任务改走 random 分支；公开代码的轴内位置索引约定并不等价于 random 分支的全局 token 索引。

WiFo 与 WiFo-2 的输出 I/Q 排列也不同：前者学习的是 interleaved 原始目标排列，后者是 channel-first。适配器分别还原，不修改原始模型文件。

`--native-check` 用完整官方 `forward` 作为参考，仅关闭重复内部噪声、固定扩展任务的随机遮挡；检查原生目标排列逐元素一致、物理遮挡一致、重建输出一致。本机两模型 × 四任务检查全部通过，输出最大绝对差为 0。

## 本机 8 样本冒烟结果

设备为本机 MPS，FP32，batch size 2。每格为 **加噪目标 NMSE / 干净目标 NMSE**，数值越低越好。

| 任务 | UPA Base | WiFo-Base | WiFo-2 Base-Dense |
| --- | ---: | ---: | ---: |
| 时间 50% | 0.02284160 / 0.01317237 | 0.04041189 / 0.03104133 | 0.03489037 / 0.02539941 |
| 频率 50% | 0.04191445 / 0.03218802 | 0.04496466 / 0.03528165 | 0.05386960 / 0.04431750 |
| 随机块 85.15625% | 0.11919214 / 0.11025147 | 0.08469380 / 0.07553482 | 0.06492677 / 0.05560367 |
| 空间组 25%，探索性 | 0.14043423 / 0.13148943 | 0.95894191 / 0.95880521 | 0.70077882 / 0.69753308 |

这张表仅证明真实数据管线能运行，且展示这 8 条样本的观测值。样本少、不是随机代表性抽样，又存在预训练预算差异，**不能提前得出最终优劣结论**。完整原始记录见 `runs/baseline-comparison/smoke-validation-8-v2-complete.json`；后续带进度输出的验证记录另行保存，不覆盖既有记录。

## 本机复跑

使用单独环境，不修改原 `.venv`：

```bash
python3 -m venv runs/baseline-assets/venv
runs/baseline-assets/venv/bin/python -m pip install -r requirements-baselines.txt
runs/baseline-assets/venv/bin/python scripts/prepare_official_baselines.py
PYTHONPATH=src runs/baseline-assets/venv/bin/python -m pytest -q tests/test_official_comparison.py
```

准备脚本会核验固定版本及 SHA256，已验证的完整权重无需重新下载。不要在正在下载的目录上并发运行第二个准备进程。

```bash
PYTHONPATH=src runs/baseline-assets/venv/bin/python \
  scripts/compare_official_baselines.py \
  --input data/d4-comparison/validation-smoke.npz \
  --split validation --mode smoke --samples 8 --batch-size 2 \
  --device mps --native-check \
  --upa-checkpoint runs/d4-full-base-seed17-backup/best-inference.pt \
  --output runs/baseline-comparison/smoke-new-run.json
```

没有 MPS 可换成 `--device cpu`。已有输出文件会被拒绝覆盖。CUDA 不可用时显式报错，不会自行启动或申请租用 GPU。

## 服务端开卡后执行

隔离目录：`/root/autodl-tmp/baseline-comparison/project`。独立 `.venv` 继承系统已安装的 PyTorch 2.8.0+cu128 / torchvision 0.23.0+cu128，新增依赖安装在该 `.venv` 内，不改原实验环境。

服务器无法直连 Hugging Face 时，使用本机已经验证的原始文件上传，并在服务器再次验证字节数及 SHA256；不切换到不明来源权重。

开卡且收到可用 SSH 后，先确认 GPU/CUDA 和三模型短推理，保留日志；不要直接长跑。以下是完整测试命令，**准备阶段不执行**：

```bash
cd /root/autodl-tmp/baseline-comparison/project
mkdir -p ../logs ../results
run_tag="$(date +%Y%m%d-%H%M%S)"
nohup env CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  PYTHONPATH=src .venv/bin/python -u \
  scripts/compare_official_baselines.py \
  --input /root/autodl-tmp/wifo/data/d4/prepared/D4/X_val.mat \
  --split test --mode full --samples 2000 --batch-size 2 \
  --device cuda --native-check --progress-every 100 \
  --upa-checkpoint /root/autodl-tmp/wifo/runs/d4-full-base-seed17/best.pt \
  --output "../results/d4-official-${run_tag}.json" \
  > "../logs/d4-official-${run_tag}.log" 2>&1 < /dev/null &
echo "$!"
```

记录启动 PID。每 100 batches 和每个任务末尾写进度，最终只接受 `complete=true`、三模型齐全、四任务各 2000 样本且输入指纹一致的报告。时间/频率作为主结果；另外两项单独标注。网络断开不应直接导致 `nohup` 子进程退出，但实例关机仍会停止运行，未完成报告不当作完整结果。

## 原 D4 实验与备份

原实验完整跑完 200 epochs，best 为 epoch 195。旧 2000 条最终测试、20 dB 加噪目标 NMSE：

| 原始任务 | 旧完整测试 NMSE |
| --- | ---: |
| temporal | 0.0370611850 |
| frequency | 0.0954927168 |
| spatial，独立天线 25% | 0.0657597612 |
| random，逐天线 token 85% | 0.0629070322 |

这些是旧协议的历史结果，不放进本次分组遮挡对比表。

本地 `runs/d4-full-base-seed17-backup/` 已保存历史、结果、源代码快照及全部模型参数的 `best-inference.pt`。该文件仅去掉 `optimizer`，保持最佳模型参数、配置和其他字段；原训练 `best.pt/last.pt` 留在服务器，不覆盖。

`inference-backup.json` 将轻量备份的哈希、大小与原 `completion.json` 中最佳检查点哈希关联。轻量备份可直接推理，**不可作为精确续训备份**。`best.pt.part` 是未完成传输，不能加载或当作完整备份。原源码快照中的 16 个模型/训练模块已逐文件与本地对应源文件核验一致。

## 验证状态与已知问题

- 本机 MPS 8 样本、本机 CPU 8 样本、无卡服务器 Linux CPU 2 样本：三模型 × 四任务全部完成；两份官方模型的完整原生前向一致性检查均通过。
- 本次专项测试：本机与服务器均为 27 项通过。无卡服务器 CPU 配额为半核，测试时设置 `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`，避免默认线程数拖慢检查。
- 验证样本导出与服务端正式 MAT loader 的前 8 条输出逐元素一致，最大误差 0；天线/频率轴没有因维度同为 32 而混淆。
- 本机 CPU/MPS 同协议的最大 NMSE 绝对差约 `4.03e-6`；记录分别保留，不要求不同计算后端逐位相同。
- 最终全库回归：247 项通过、2 项失败。分别为已有 D19 注册表断言，以及已有精确续训测试的浮点逐位相等断言；这两项也在原 `.venv` 中单独复现。后者观测到极小权重差异，另一轮出现约 `2.65e-8` 的 best-score 差异。本轮没有为了通过这些测试去改动原训练代码。
- 失败详情见 `logs/baseline-regression-final.log` 和 `logs/baseline-existing-test-check.log`。不将全库状态宣称为“全部通过”。
- 准备阶段服务器权重已经重复校验，独立依赖环境 `pip check` 通过；当时未申请或启动 GPU。用户开卡后，CUDA 短测及最终 2000 样本评测已完成，见文末；仍未执行新的训练或微调。

准备状态汇总保存到 `runs/baseline-comparison/readiness.json`；服务器 CPU 原始记录为 `runs/baseline-comparison/smoke-linux-cpu-2.json`。

## 训练阶段不要混淆

后续若决定做 D4 微调，必须新建实验目录、从原始官方权重出发，只用训练集更新参数、验证集选 checkpoint，并明确损失目标、遮挡协议、轮数、学习率和是否统一训练预算。梯度累计不是推理需求；微调时若实际 batch 足够，也不强制增加。

这会是“我们实现的 D4 微调实验”，不能在 WiFo-2 官方训练代码尚未公开时称为“完整复现其原始预训练”。本轮未启动任何新的训练或微调；开卡后默认先做已经准备好的完整检查点评测。

## 2026-11-06 完整 CUDA 评测结果

用户开卡后使用 NVIDIA RTX PRO 6000 Blackwell Server Edition，先完成 32 条验证样本的三模型四任务 CUDA 短测，再运行完整 2000 条最终测试。正式评测从北京时间 14:16:33.695 到 14:19:26.069，耗时 **172.374 秒（约 2 分 52 秒）**，不含连接、短测和结果整理。

协议为 `d4-official-aligned-v2`：20 dB AWGN、FP32、固定 batch size 2、seed 17。三模型输入和物理遮挡指纹完全相同；两份官方模型的八项完整原生前向检查全部通过，最大差为 0。逐项核对 2000 个有限非负样本分数，并重新计算全部 24 个目标均值。原 UPA 最佳检查点的 SHA256 在评测前后不变。

每格为 **加噪目标 NMSE / 干净目标 NMSE**，越低越好：

| 任务 | 二维 UPA Base | WiFo-Base | WiFo-2 Base-Dense |
| --- | ---: | ---: | ---: |
| 时间 50%，主对比 | 0.03712002 / 0.02735188 | 0.04822858 / 0.03859174 | 0.04936276 / 0.03973640 |
| 频率 50%，主对比 | 0.09574163 / 0.08664508 | 0.07556446 / 0.06625942 | 0.09094033 / 0.08180836 |
| 随机块 85.15625%，补充 | 0.12670932 / 0.11797478 | 0.08589394 / 0.07674826 | 0.08086984 / 0.07167438 |
| 空间组 25%，探索性 | 0.15163814 / 0.14291645 | 0.93560153 / 0.93488766 | 0.61521283 / 0.61122197 |

本次已训练检查点对比中，时间项由我们的 UPA 最低，频率项由 WiFo 最低，随机块项由 WiFo-2 最低；两个目标口径的排序一致。空间组不属于官方 antenna 基准，不能据此声称超过论文空间结果。随机/空间遮挡不同于旧 D4 测试，不将旧分数混入本表。预训练数据和预算不匹配，也不将此结果归因于纯架构差异。

结果文件：

- 完整逐样本报告：`runs/baseline-comparison/d4-official-20261106-141632.json`。
- 双目标线性及 dB 汇总：`runs/baseline-comparison/d4-official-20261106-141632-summary.md`。
- 加噪目标图：`runs/baseline-comparison/d4-official-20261106-141632-noisy-target.png`。
- 干净目标图：`runs/baseline-comparison/d4-official-20261106-141632-clean-target.png`。
- 完成核验记录：`runs/baseline-comparison/d4-official-20261106-141632-completion.json`。
- GPU 与环境记录：`runs/baseline-comparison/d4-official-20261106-141632.environment.json`。
- 服务端原始结果：`/root/autodl-tmp/baseline-comparison/results/d4-official-20261106-141632.json`。

原始报告已下载至本机，并与服务器 SHA256 核对一致：`fc6ed6817538fde732f65707097bc1813155e401121a1c92295cf7bedc916f09`。不覆盖原准备阶段的 `readiness.json`，以该次评测的独立完成记录为准。
