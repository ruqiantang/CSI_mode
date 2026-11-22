# 租卡训练准备与交接

更新日期：2026-11-03。基线提交：`b63afa9c36fde75f6b6bc9e46c0a9d407ecd60c9`。

**当前结论：D4 单次完整训练的分阶段入口已准备，实际 CUDA/数据容量验收后再开训。**
用户已指定 Full Base / D4 / 200轮 / seed17，默认物理 batch128、不启用梯度累积，见 `docs/d4-full-training-runbook.md`。
本次不租用服务器、不发生云端训练费用、不下载完整数据集；本文件还保留 D1–D16 六次论文主实验的后续计划，不自动执行。
正式协议以 `TRAINING_PROTOCOL.md` 为准，不能把旧 pilot、debug 配置的结果当成正式结果。
旧 D4 缩减项、梯度累积状态和完整性审计见 `docs/training-completeness-audit.md`。

## 1. 当前工作目录与改动

- 本机目录：`/Users/tangruqian.1/Desktop/wifo`，仓库直接放在这里，没有再套一层目录。
- 远端：`https://github.com/ruqiantang/CSI_mode.git`；没有创建分支、提交或推送。
- `scripts/download_api.py`：支持按数据集/文件选择、只列清单、`.part` 续传、字节数检查、失败非零退出；不在异常中输出带授权的 curl 命令。
- `scripts/check_data.py`：检查 MATLAB v5/v7.3 变量、复数格式、维度、样本数、有限值，并输出 JSON 清单；可选全扫描和 SHA-256。正式预训练只接受现有 loader 支持的 v7.3/HDF5。
- `tests/test_download_api.py`、`tests/test_check_data.py`：下载失败、文件保护、样本数混用、形状及内容检查的回归测试。
- `src/wifo_upa/noise.py` 与两模型 forward：按 batch 功率注入一次 20 dB 噪声，encoder、监督目标和 NMSE 共用带噪 CSI；checkpoint 记录/检查 SNR，评估新增固定 seed 与样本数记录。回归测试见 `tests/test_noise.py`。
- `scripts/prepare_d4.py` / `scripts/d4_full_run.py`：全量 D4 检查、无损 HDF5 准备、默认只打印计划、CUDA preflight、训练/续训/最终评估防混用。
- 训练器新增可选累积、原子 checkpoint 与 RNG/GradScaler 恢复；每轮全量 validation 选 best，MAT 评估默认全量，NMSE 按逐样本均值汇总。
- 数据和模型输出放在已忽略的 `data/`、`checkpoints/`；不要把凭据、数据或权重提交到 Git。

## 2. 租机之前需要确定

提供以下非敏感信息即可先排方案，暂时不需要密码：

1. 平台、GPU 型号/张数/单卡显存，以及可接受的费用上限和训练时长。
2. CPU 核数、主机内存、持久盘路径/剩余空间、出网条件。
3. SSH 主机、端口、用户名；优先临时 SSH 公钥授权或平台终端登录。
4. 本次范围已经确定为 D4 单次完整训练；不默认追加 WiFo/Full 各三个 seed 的六次论文实验。

硬件决策先短时 benchmark，不承诺某个卡型一定装得下 Full Base 的物理 batch 128。
当前代码没有 DDP，多张卡不会自动并行；梯度累积仅作为显式备选，默认步数1。
本次 D4 先验证目标物理 batch128，若 OOM 不自动改变协议；根据实测结果另行决定小 batch 或硬件。

存储先按至少约 100 GB 空余空间规划数据、环境和少量 checkpoint，多版本留存再加余量；这是工程预算而非已测占用。
`--preload` 的内存需求应依据检查清单的 `estimated_pretraining_ram_bytes` 加上模型、Python 和 worker 开销估算，不能把压缩 MAT 的磁盘大小当内存大小。
当前 `--num-workers > 0` 会隐式启用 preload；首次小跑使用 `--num-workers 0`，多进程方式和内存共享要在实际镜像上验证。
按当前形状注册表、每数据集 10000 样本和 complex128 估算，D1–D16 纯数据约为 `42270720000` 字节（39.37 GiB），还不包括其余运行开销。

## 3. 数据来源及分割：最重要的约束

### 3.1 D1–D16 正式数据

分享链接：`https://disk.pku.edu.cn/link/AA003E48DD5EF343C18ACD92ACF3BB8E3E`。
2026-11-03 读取分享元数据得到 `type=anonymous`、`title=dataset4train`、`password_required=false`。
本次没有获取匿名 token 或读取全量文件目录；文件清单和当前总字节数还需在下载阶段复核。
匿名下载 token 与租卡平台的账户密码是两回事，获取步骤见 `docs/anyshare-api.md`。

按仓库已冻结的文件协议检查，不根据英文文件名自行猜测用途：

| 文件 | 预期样本数 | 原审计记录的内部变量 | 用途 |
| --- | ---: | --- | --- |
| `X_train.mat` | 9000 | `X_train` | 预训练 |
| `X_test.mat` | 1000 | `X_val` | validation，但按论文与 train 一起用于预训练 |
| `X_val.mat` | 2000 | `X_test` | 保留给最终 inference |

预训练为每数据集 10000、D1–D16 总计 160000 样本。**不能把 `X_val.mat` 加进预训练。**
正式数据与 Hugging Face 公共数据使用不同目录，避免同名 `X_test.mat` 覆盖或混用。

### 3.2 D17/D18 公共数据：来源已检查，论文口径仍待确认

官方 WiFo README 指向 `https://huggingface.co/datasets/liuboxun/WiFo-dataset`。
2026-11-03 请求该仓库 API 时，返回的实际仓库 ID 为
`pku-pcni-lab/RF-only_channel_dataset_for_WiFo`，revision 为
`59bcb9c72ce82fb21f1be828a9f9c6bcb50643f6`。
两种地址返回的 D17/D18 路径、字节数和 LFS SHA-256 相同，不能再把它们当成两套独立数据。

| 路径（仓库内） | 字节数 | LFS SHA-256 |
| --- | ---: | --- |
| `dataset/D17/X_test.mat` | 251727155 | `ec464e45a3f4c96c4a5f2e63f9b1817d5b2181f49a4f69e9a598f2df90f9416f` |
| `dataset/D18/X_test.mat` | 380464242 | `feea3178d24a5c5f551f16bf270d580259a67f061be04ee91cab96661692da0b` |

本次还以 HTTP Range 各读取了 64 KiB 文件头，没有下载完整文件：
D17 是压缩 MATLAB v5，变量 `X_val`，维度为 `[B,T,K,N]=[1000,16,32,32]`，具有复数标志；
D18 是 MATLAB v7.3/HDF5，变量 `X_val`，维度为 `[K,N,T,B]=[64,16,24,1000]`，字段为 `real/imag`。
分别用 SciPy `whosmat` 和 h5py 读取了头部元数据：两者都是 1000 样本，不是 2000。
下载后仍须核对完整文件，并确认公开文件与论文所述 2000 inference 样本的关系，才能标记为正式 zero-shot 结果。
D17/D18 不参与预训练；按冻结协议忽略 D19。

## 4. 服务器环境与本地改动同步

优先选择已安装 NVIDIA 驱动和 CUDA 版 PyTorch 的 Linux 镜像，建议 Python 3.11。
仓库声明 `torch>=2.0`，但训练实际调用 `torch.amp.GradScaler`，不要选过旧版本；以实际 CUDA 验证结果为准。
不要直接照搬旧 `setup_server.sh`：它会改全局 pip 镜像且固定安装 cu121；本次没有运行它。
如果镜像没有可用的 CUDA 版 PyTorch，根据实际驱动到 `https://pytorch.org/get-started/locally/` 选安装命令，不能用本机 macOS 的环境替代。

远端先 clone 仓库，再同步本次尚未提交的本地改动。以下占位符须替换为实际连接信息；不使用 `--delete`：

```bash
rsync -av -e 'ssh -p SSH_PORT' \
  --exclude='.venv/' --exclude='data/' --exclude='checkpoints/' \
  --exclude='logs/' --exclude='runs/' --exclude='experiments/' \
  --exclude='.env' --exclude='*.token' --exclude='__pycache__/' \
  --exclude='.pytest_cache/' --exclude='.git/' --exclude='*.egg-info/' \
  ./ USER@HOST:/PERSISTENT_PATH/wifo/
```

仅在远端仓库根目录、确认镜像的 PyTorch 可用之后执行：

```bash
set -euo pipefail
nvidia-smi
df -h .
free -h
python3 -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available()'
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -e '.[dev]' huggingface_hub
python -m pip check
mkdir -p data checkpoints logs experiments
python -m pip freeze > logs/server-environment.txt
git rev-parse HEAD > logs/source-revision.txt
git status --short > logs/source-working-tree.txt
python scripts/verify_cuda.py --config configs/little.yaml --dataset D5 --samples 2 --batch-size 1
python scripts/verify_cuda.py --config configs/little.yaml --dataset D5 --samples 2 --batch-size 1 --amp
```

`--system-site-packages` 是为了复用镜像已验证的 GPU 包，不是完全隔离环境；安装依赖后再次核对 CUDA。
保存实际代码快照以及环境清单，因为 Git revision 本身不包含本次未提交改动。

## 5. 数据下载与验收命令

以下命令在 Linux 服务器、已激活环境的仓库根目录执行。先将 `DATA_ROOT` 改到持久盘，避免实例释放后丢失数据。
能在不计 GPU 费用的存储/CPU 阶段下载，就先下载；不要让昂贵 GPU 空等网络。

```bash
export DATA_ROOT="$PWD/data"
mkdir -p "$DATA_ROOT/pretraining" "$DATA_ROOT/public" logs
```

### 5.1 先列清单、只拉 D4

将有效 `ANYSHARE_TOKEN` 放到本地 `.env` 或环境变量，文件权限设为 `600`；不要提交或把 token 打印到日志。

```bash
python scripts/download_api.py --datasets D4 --list-only
python scripts/d4_full_run.py --stage download --data-root "$DATA_ROOT/d4"
python scripts/d4_full_run.py --stage prepare --data-root "$DATA_ROOT/d4"
```

token 过期则重新获取；重跑会续传 `.part`。只有大小匹配才发布最终文件，失败时返回非零状态。
已有同大小文件仅跳过下载，不代表通过内容校验。若验证失败，先保留诊断、把坏文件移开后重新下载，不要直接开训。

### 5.2 全量 D1–D16

```bash
python scripts/download_api.py --list-only
python scripts/download_api.py --output "$DATA_ROOT/pretraining"
python scripts/check_data.py --data-root "$DATA_ROOT/pretraining" \
  --scan-all --sha256 --output logs/data-pretraining.json
```

预期 48 个文件，`pretraining_samples=160000`，错误数为零。
默认只验证首尾样本的有限值；`--scan-all` 才验证每个样本。HDF5 按样本读取；压缩 MATLAB v5 需要把当前单个文件读入内存，再做检查。
SHA-256 建立本地清单，不自动证明与未提供校验和的 PKU 源一致。
如果只下载了 `--files X_train.mat X_test.mat`，预训练数据具备后仍需补齐 `X_val.mat` 才能通过完整正式数据检查。

### 5.3 公共 D17/D18：锁定 revision

```bash
hf download pku-pcni-lab/RF-only_channel_dataset_for_WiFo \
  dataset/D17/X_test.mat dataset/D18/X_test.mat \
  --repo-type dataset --revision 59bcb9c72ce82fb21f1be828a9f9c6bcb50643f6 \
  --local-dir "$DATA_ROOT/public"
(
  cd "$DATA_ROOT/public/dataset"
  printf '%s  %s\n' \
    ec464e45a3f4c96c4a5f2e63f9b1817d5b2181f49a4f69e9a598f2df90f9416f D17/X_test.mat \
    feea3178d24a5c5f551f16bf270d580259a67f061be04ee91cab96661692da0b D18/X_test.mat \
    | sha256sum --check
)
python scripts/check_data.py --data-root "$DATA_ROOT/public/dataset" \
  --layout public-test --datasets D17 D18 --expected-public-samples 1000 --scan-all --sha256 \
  --output logs/data-public.json
```

公共数据检查成功仅代表文件可读且满足形状/数值约束，不代表正式 inference 样本口径已经解决。
旧 `download_data.py` 只按“文件非空”跳过下载，不适合用来判定正式数据完整性。

## 6. 租卡当天的执行顺序

### 6.1 工程小跑与断点测试

通过 D4 数据检查和 CUDA 检查后，先运行下面的小规模 Full 调试实验；这不是正式训练，也不用于汇报模型性能：

```bash
python -u scripts/pretrain.py --config configs/debug_full.yaml --model-type upa \
  --data "D4=$DATA_ROOT/d4/prepared/D4/X_train.mat" \
  --val-data "D4=$DATA_ROOT/d4/prepared/D4/X_test.mat" \
  --samples-per-dataset 16 --val-samples-per-dataset 16 --epochs 2 --warmup-epochs 0 --batch-size 1 \
  --task-schedule sequential --precision tf32 --num-workers 0 --device cuda \
  --checkpoint checkpoints/smoke-full-seed17.pt --seed 17 \
  2>&1 | tee logs/smoke-full-seed17.log
```

WiFo 小跑改为 `configs/debug_wifo.yaml`、`--model-type baseline` 和独立的 checkpoint/log 路径。
断点工程测试在首轮 checkpoint 写完后中断进程，再复用同一命令加 `--resume`，总轮数仍为2。
不要通过更改总 epochs 做续训测试；现在会拒绝改变 scheduler 规划的续训。
正式续训应保持原定总轮数、数据、配置和种子不变。

### 6.2 Base 档显存和吞吐测试

先分别测试 WiFo 和 Full 的 D14 长序列场景，再测 D4。一次只扩大一个配置，不直接从 128 开始：

```bash
python scripts/bench.py --config configs/wifo_base_paper.yaml --model-type baseline \
  --dataset D14 --batch-size 1 --samples 128 --warmup-steps 2 --steps 5 --precision tf32
python scripts/bench.py --config configs/full_base_geometry.yaml --model-type upa \
  --dataset D14 --batch-size 1 --samples 128 --warmup-steps 2 --steps 5 --precision tf32
```

通过后按 2、4、8 逐档增加，记录显存、samples/s、step 时间和费用；OOM 后降档，不自动改精度混入主实验。
若继续测大 batch，保持 `--samples` 足够覆盖 warmup/测量且为 batch 的整数倍；
当前 benchmark 会把不足 batch 的尾批按满 batch 计数，不能用这种情况的 samples/s 估算费用。
合成数据 benchmark 不含真实 HDF5 I/O 瓶颈，应再做短真实数据测试。

### 6.3 正式任务启动门槛

只有第 7 节阻塞项解决，并明确费用上限后，才生成/执行完整训练命令：

- 配置固定为 `configs/wifo_base_paper.yaml` 和 `configs/full_base_geometry.yaml`。
- 32 个 `--data` 参数：D1–D16 各自的 `X_train.mat` 与 `X_test.mat`；不是只接 16 个 train 文件。
- `epochs=200`、warmup 5、有效 batch 128、LR `5e-4`、`task_schedule=sequential`、主结果 `precision=tf32`。
- 两个正式配置均为 `noise_snr_db: 20.0`，新噪声协议必须独立保存结果，不能静默续训旧无噪声 checkpoint。
- 种子 17/18/19，每模型三次；checkpoint、日志、配置和数据清单分开保存。
- 先测单个短实验的实际速度，再估算六次训练总耗时/费用，不根据标称算力承诺价格。
- 持久化 checkpoint，定期回传本机；使用 `tmux` 等会话管理避免 SSH 断线结束训练。

## 7. 正式训练前的代码/协议状态

| 项目 | 当前证据 | 下一步 |
| --- | --- | --- |
| 20 dB runtime 噪声 | 已实现；核实官方同一带噪数据同时用于 encoder、loss 和 NMSE | 两模型统一按 batch 功率注入一次，不重复标准化；保留 `noise_snr_db` 配置与 checkpoint 防混用检查 |
| 有效 batch 128 | 默认物理128；可选累积、尾批权重、optimizer/scheduler 计数已有测试 | D4 优先实测物理128，不需要就不启用累积 |
| D17/D18 inference | 官方 URL 目前解析为同一个公共仓库，两个文件头均为 1000 样本 | 与论文/作者发布协议核对 2000 样本口径；未解决前只称公共数据评估 |
| 严格续训 | 原子保存模型/优化器/scheduler/RNG/GradScaler，CPU 中断恢复测试通过 | 仍需真实 CUDA 验证，不承诺跨设备位级复现 |
| CUDA 与容量 | 本机是 macOS，无 NVIDIA CUDA 验证结果 | 在实际租机镜像上跑 forward/backward、AMP、Base benchmark |
| 评估完整性 | MAT 默认全量、逐样本 NMSE、尾批样本数加权；D4 最终入口要求200轮完整记录 | 到实际数据上验收9000/1000/2000及全部四任务 |

本次补齐 D4 完整执行流程与可选累积，默认不启用累积；没有重写既有训练结果。
`WIFO_VS_FULL_PLAN.md` 第 11 节旧命令自身已标注不能直接执行，不要跳过该警告。

## 8. 验证记录与边界

2026-11-03 加噪阶段的本机验证记录（D4 新增验证记录见专项 runbook）：

| 检查 | 结果 |
| --- | --- |
| 本地环境 | macOS arm64，独立 `.venv`，Python 3.9.6 / PyTorch 2.8.0 / h5py 3.14.0 / SciPy 1.13.1 / NumPy 2.0.2 |
| 依赖完整性 | `python -m pip check` 通过 |
| 新增下载/数据检查测试 | `26 passed` |
| 20 dB／模型／训练／评估针对性回归 | `90 passed`，包含两模型的模拟 HDF5 预训练、checkpoint 与固定 seed 评估 |
| 全仓库测试 | `166 passed, 1 failed` |
| CPU smoke | `python -m wifo_upa.smoke_test` 通过 |
| 语法及补丁空白检查 | `compileall`、`git diff --check` 通过 |
| CUDA | `torch.cuda.is_available() == False`，本机不能验证 NVIDIA CUDA |

全仓库唯一失败是既有 `tests/test_data.py::test_dataset_registry_contains_d1_through_d19`：
旧测试要求 D1–D19，但当前注册表只有 D1–D18，冻结协议也明确忽略 D19。
本次未修改该旧测试或为通过测试虚构 D19 数据；它不是新增下载/校验或加噪代码引起的失败。
复现命令为 `.venv/bin/python -m pytest -q`。

初次数据准备日志保留在 `logs/preparation-tests.log`、`logs/full-tests.log`、`logs/smoke-test.log`；
本次加噪后的日志为 `logs/noise-tests.log`、`logs/full-tests-noise.log`、`logs/smoke-test-noise.log`。
本机包版本清单在 `logs/local-environment.txt`，不能把 macOS 的环境直接作为 Linux CUDA 环境使用。
下载工具的回归测试使用受控的本地模拟，不代表已实际下载 PKU 的完整大文件。
未做：租卡、真实 CUDA 训练、完整 D1–D16 下载、正式 200 epoch、正式 zero-shot 评估。

## 9. 凭据处理

优先使用临时 SSH 公钥授权或平台终端。不要把长期密码、SSH 私钥、token 粘贴到仓库、README 或日志里。
必须用 token 时放入服务器本地 `.env` 或环境变量，`.env` 设为 `600`；不通过 rsync 复制凭据。
到实际连接阶段再按平台选择授权方式，不需要现在发送账户密码。
