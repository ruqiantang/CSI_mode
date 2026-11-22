# D4 单次完整训练与 SSH 交接

## 本次范围

这是用户要求的 **D4 / Full UPA Base / seed 17 单次完整训练**。不自动扩展到 WiFo 对照、
D1–D16 联合预训练或多 seed 实验，也不宣称已经完成论文复现。
现在只准备代码和执行流程；尚未连接租机、下载全量 D4 或启动付费训练。

| 项目 | 本次固定值 |
| --- | --- |
| 模型 | `configs/full_base_geometry.yaml`，encoder/decoder width 512、depth 6/4、heads 8、21,326,720 参数 |
| 数据形状 | `[T,K,Nh,Nv]=[16,32,4,8]`，1024 tokens |
| Training | `D4/X_train.mat`，全部 9000 样本 |
| Validation | `D4/X_test.mat`，全部 1000 样本；不进入训练 |
| Final inference | `D4/X_val.mat`，全部 2000 样本；不用于调参或选 checkpoint |
| Epochs / warmup | 200 / 5；没有 early stopping |
| Batch | **默认物理 batch 128，不启用梯度累积（`grad_accum_steps=1`）** |
| Optimizer | AdamW，LR 5e-4，weight decay 0.05，gradient clipping 1.0，cosine schedule |
| 任务 | 每批依次 random .85 / temporal .50 / frequency .50 / antenna .25，四任务梯度平均 |
| 精度 / 噪声 | TF32 / 20 dB；同一带噪 CSI 用于输入、loss 和 NMSE |
| Seed | 训练 17，固定验证 10017，最终 inference 17 |
| 选 best | 每轮验证 random/temporal/frequency 的线性 NMSE 均值最低；另记录 antenna |
| 最终报告 | 200 轮完成后，仅对 validation 选出的 best 做四任务全量 inference |

`Full` 不等于全量。不要改用宽度 256 的 `configs/full.yaml`，也不要续训旧 Small/20 epoch/无噪声 D4 checkpoint。
本次固定将 1000 validation 留出；这与论文 D1–D16 train+validation 联合预训练的范围不同。
文件名与内部变量可能交叉，按上述**文件映射、维度和样本数**验收，不按变量名猜用途。

### 梯度累积不是必需项

只要完整 Full Base 的 **forward + backward + optimizer** 能稳定容纳物理 batch 128，就直接用 128。
默认 71 个 batch/optimizer updates 每轮：70×128 + 最后 40，**不丢弃尾批**，共 14,200 次 optimizer updates。
四个任务不是四倍 batch；每批四次前向/反向后仅更新一次参数。

只有实测显存不足且确认采用小 batch 时，才显式指定例如 `--micro-batch 16`，得到 16×8=128。
入口不会自动降 batch、改 BF16、换 Small 或缩短训练。更换 batch 后必须重新 benchmark，再开始新 run。
备选累积按实际窗口样本数加权，尾窗口 40 个样本仍完整更新；scheduler 跟实际 optimizer updates 走。
噪声功率与共享 mask 按实际 forward batch 生成，所以小 batch 累积不保证与物理 128 的随机轨迹相同。

## 1. 到时提供的信息

- SSH 主机、端口、用户名，优先临时公钥授权；现在不需要密码或私钥。
- GPU 型号/单卡显存、CPU/内存、持久盘路径、剩余空间和出网条件。
- 可接受的费用和时间上限、平台停机/释放规则；脚本结束不等于平台停止计费。

只使用一张 GPU；当前没有 DDP。连接时先确认主机密钥，不设置 `StrictHostKeyChecking=no`。
实际工作顺序：核对硬件和盘 → 同步代码 → 下载/校验 → GPU 小跑和容量测试 → 核算预算 → 完整训练。

## 2. 同步代码与环境

本次修改尚未提交，远端只 `git clone` 不包含这些修改。同步当前工作树到持久盘，保留远端数据，不使用 `--delete`：

```bash
rsync -av -e 'ssh -p SSH_PORT' \
  --exclude='.git/' --exclude='.venv/' --exclude='data/' --exclude='runs/' \
  --exclude='checkpoints/' --exclude='logs/' --exclude='experiments/' \
  --exclude='.env' --exclude='*.token' --exclude='__pycache__/' \
  --exclude='.pytest_cache/' --exclude='*.egg-info/' \
  ./ USER@HOST:/PERSISTENT_PATH/wifo/
```

在远端仓库根目录复用镜像中已验证的 CUDA PyTorch，不改驱动、不运行旧 `scripts/setup_server.sh`：

```bash
nvidia-smi
df -h .
free -h
python3 -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available()'
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pip check
export CUDA_VISIBLE_DEVICES=0
```

安装后再验证 CUDA；不要盲目覆盖镜像的 GPU 包。TF32 入口要求计算能力至少 8.0。
只做 D4 不需要下载 D17/D18 或安装其下载工具。
complex128 全部 12000 个 D4 样本的纯数据大小约 2.93 GiB；原始文件、转换副本、模型/优化器和环境另占空间。
v5 解压需要单文件内存；默认 workers=0 懒加载。`--num-workers > 0` 会 preload，改动前先核算主机内存。

## 3. 分阶段执行

以下变量都指向远端持久盘，所有阶段使用相同参数。默认物理 batch 是 128。

```bash
export DATA_ROOT="/PERSISTENT_PATH/wifo/data/d4"
export RUN_DIR="/PERSISTENT_PATH/wifo/runs/d4-full-base-seed17"
python scripts/d4_full_run.py --data-root "$DATA_ROOT" --run-dir "$RUN_DIR"
```

不传 `--stage` **只打印计划**，不建训练目录、不下载、不做 GPU 运算。
不要绕过入口直接复制打印的底层命令来跳过检查。

### 下载与准备：不需要 GPU

有效 `ANYSHARE_TOKEN` 放在远端环境变量或权限为 600 的本地 `.env`，获取方式见 `docs/anyshare-api.md`。
它是 PKU 下载授权，不是 SSH 密码。不要将凭据写进命令日志或源码。

```bash
python scripts/d4_full_run.py --stage download --data-root "$DATA_ROOT" --run-dir "$RUN_DIR"
python scripts/d4_full_run.py --stage prepare --data-root "$DATA_ROOT" --run-dir "$RUN_DIR"
```

只下载 D4 三个文件；下载失败可续传 `.part`。若平台支持，先在不计 GPU 费用的阶段完成下载。
prepare 逐文件全扫描、校验 9000/1000/2000、拒绝 NaN/Inf/全零样本并保存 SHA-256。
v5 数据无损换轴为 `[K,N,T,B]` 的 canonical HDF5；原始 HDF5 复制，不重复加噪或标准化。
canonical HDF5 供 Python loader 使用，不承诺是可直接由 MATLAB 打开的 v7.3 文件。
保留 raw，逐样本核对转换值与 dtype，再原子发布输出；已有不同内容不会被覆盖。
清单位于 `$DATA_ROOT/prepared/d4-manifest.json`。本地 SHA-256 证明后续文件一致性，不是作者签发的校验和。

### GPU preflight：短小跑，不是正式训练

```bash
python -u scripts/d4_full_run.py --stage benchmark --data-root "$DATA_ROOT" --run-dir "$RUN_DIR"
```

使用真正的 Full Base、20 dB、四任务和当前 batch，在 training 前 384 个样本上执行 warmup、
两次有效 batch 更新、评估及 checkpoint 保存/加载。这里只缩小**容量测试**，正式入口没有样本截断参数。
记录实际显存、速度、环境版本及粗略 200 轮时间估计；保留至少 10% 显存余量。
估计不含完整 checkpoint I/O，不能当成耗时/费用保证。先结合卡价确认预算，再调用 train。
若 OOM，不会自动用累积继续训练；先停止、讨论实测结果，必要时显式改 batch 后重跑 benchmark。

### 正式训练与最终评估

在 `tmux new -s d4` 中激活上述环境、设置变量，再执行，避免 SSH 断开结束进程：

```bash
mkdir -p "$RUN_DIR"
set -o pipefail
python -u scripts/d4_full_run.py --stage train --data-root "$DATA_ROOT" --run-dir "$RUN_DIR" \
  2>&1 | tee -a "$RUN_DIR/train.log"
```

入口要求匹配的成功 CUDA preflight、未变更的代码/配置/数据/环境及足够空闲显存，禁止 CPU fallback。
每轮对全部 1000 validation 样本评估全部任务，验证 RNG 与训练隔离，固定噪声/掩码用于选 best。
训练完再单独执行最终评估；若不足 200 轮、任一轮训练/验证样本不足，入口拒绝 inference：

```bash
python -u scripts/d4_full_run.py --stage evaluate --data-root "$DATA_ROOT" --run-dir "$RUN_DIR" \
  2>&1 | tee -a "$RUN_DIR/evaluate.log"
```

评估默认读取所有 MAT 样本。NMSE 先逐样本算误差/功率，再按样本数平均，尾批不被过度加权。
最终固定使用 validation 选出的 best，不通过比较 inference 来再次选权重。

## 4. 断线与恢复

SSH 断线而 tmux 内进程仍运行时，只需 `tmux attach -t d4`，**不要再启动一个训练进程**。
若训练进程确实退出，使用原参数：

```bash
python -u scripts/d4_full_run.py --stage resume --data-root "$DATA_ROOT" --run-dir "$RUN_DIR" \
  2>&1 | tee -a "$RUN_DIR/resume.log"
```

checkpoint 原子保存模型、optimizer、scheduler、RNG（Python/NumPy/CPU/CUDA）、GradScaler、累计更新数和历史。
从最后完整 epoch 恢复，最多重跑未完成的一轮；不做 batch 中途恢复。
总轮数始终 200，不能改成“再训 200 轮”，也不能改变 batch、worker、数据、seed、精度或配置继续冒充同一次实验。
CPU 自动化测试验证了中断/续训与不中断训练的一致性；尚未在真实 CUDA 上验证，不承诺跨设备逐位一致。
旧缺少恢复元数据的 checkpoint 不作为本次正式 run 的续训入口。

## 5. 交付和完成标准

- `run.json`：冻结协议、物理/有效 batch、环境版本、实际代码与数据清单的 SHA-256。
- `source.tar.gz`：实际训练代码快照，包含未提交修改，不包含 `.env`、token、数据或权重。
- `preflight.json` / `preflight.pt`：容量测试记录/临时权重；不是正式训练结果。
- `last.pt`：最近完整轮次；`best.pt`：validation 选定权重；`history.json`：逐轮指标。
- `test-best.json`：全部 2000 inference 样本的四任务结果；`completion.json`：完成凭据。

定期将 run 目录回传本机，确认文件完整后才停机/释放实例。不要同步远端凭据。
验收要求：last epoch=200；每轮 9000 training、1000 validation；最终 2000 inference；
正确 Base 架构、batch128、TF32、20 dB、seed17，全程无偷偷降级。

本地测试覆盖数据转换、漏/错分割防护、全量评估、尾批、可选梯度累积、原子保存与续训。
本机没有 NVIDIA CUDA；真实数据可用性、显存、吞吐及付费训练结果仍必须到租机上确认。

本轮本地验收：`pytest` 全仓库 **206 passed / 1 failed**，唯一失败为原有 D19 注册表断言，未为本任务修改该历史冲突。
`compileall`、`pip check`、CPU smoke、默认 plan（物理128 / accumulation1 / 71 updates / 最后40）及 `git diff --check` 通过。
日志：`logs/full-tests-d4.log`、`logs/d4-core-tests.log`、`logs/d4-readiness-tests.log`、`logs/smoke-test-d4.log`、`logs/d4-full-plan.json`。
