# Adaptive 3D-RoPE 与 HeterCSI：D4 服务器测试

准备日期：2026-11-11；2026-11-12 更新跨平台短测输入。仅使用已验证的公开模型参数进行冻结推理，不训练、不微调。

2026-11-12 的 RTX 6000D / Linux 检查发现，Mac 与 Linux 的 CPU 正态随机数计算有微小浮点差异，导致重新生成的 8 样本短测输入无法通过逐字节指纹检查（加噪输入最大差约 2.4e-7）。短测现使用 `validation-fixtures.npz` 中保存的原始参考输入，继续严格检查文件 SHA256、干净样本、掩码和原始物理指纹，以及原有逐样本分数容差。完整测试仍使用原有 Linux CPU 噪声生成流程；四任务各 2000 样本的完整指纹已复算，与旧三模型结果完全一致。首次失败输出保留在服务器 `results-run01`，修复后使用新结果目录。

## 固定实验

- 最终测试：D4 `X_val.mat`，2000 样本；4×8 UPA，T=16，K=32。
- 输入：原始 CSI 幅度不变，统一 20 dB AWGN；FP32、batch 2、seed 17。
- 时间预测：前 8 帧观测，预测后 8 帧。
- 频率外推：前 16 个子载波观测，预测后 16 个。
- 随机重建：4×4×4 物理块，218/256 块隐藏。
- 天线维重建：随机两个四天线组，共 8/32 根。
- 两列指标都用加噪输入，分别参考带噪/干净目标。只在隐藏区域计算逐样本 NMSE，线性平均后转 dB。
- 与 2026-11-06 Full、WiFo、WiFo-2 的完整测试逐样本顺序、输入噪声及块掩码指纹一致才允许合表。

固定最终数据文件 SHA256：

`d1efd39fe9ceda50dd6571aeb1a70f4907c83599d335559e947fec430f2dfc6d`

原服务器记录位置：`/root/autodl-tmp/wifo/data/d4/prepared/D4/X_val.mat`。
收到新机器信息后先检查持久盘是否保留此文件；若缺失，再通过原 D4 数据获取流程恢复。部署包只含 8 个验证样本，不含完整测试数据，不能用这 8 个样本代替正式测试。文件哈希不匹配时先核对数据来源和逐样本一致性，不跳过检查。

## 部署

本地构建入口：`scripts/build_d4_candidate_bundle.py`。
默认输出：`runs/d4-public-candidates-deploy.tar.gz` 及旁边的 `.sha256`、`.receipt.json`。旧包保留；包含固定短测输入的新包使用 `--output runs/d4-public-candidates-deploy-v2` 构建。

包内包括两个模型的完整推理参数、逐模型提取校验记录、固定版本的官方源码及许可证、配置、8 样本参考结果、旧三模型原始结果、正式测试入口。省略 optimizer/scaler、下载分段和本机 macOS 虚拟环境。

上传压缩包与校验文件，在单独目录部署：

```bash
sha256sum -c d4-public-candidates-deploy.tar.gz.sha256
tar -xzf d4-public-candidates-deploy.tar.gz
cd d4-public-candidates-deploy
sha256sum -c SHA256SUMS
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# 根据 GPU/驱动选择 PyTorch 2.8.0 对应 CUDA wheel；以下适用于兼容 CUDA 12.8 的机器。
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -c 'import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0))'
```

CUDA 兼容性和 Linux 数值检查需要在租用机器上验收；本机的 CPU 检查不能代替这一步。

## 启动与进度

以下结果目录必须尚不存在；使用绝对路径。单卡即可，两个模型在独立进程中顺序运行。

```bash
mkdir -p /root/autodl-tmp/d4-public-results
nohup bash scripts/launch_d4_public_candidates.sh \
  /root/autodl-tmp/wifo/data/d4/prepared/D4/X_val.mat \
  /root/autodl-tmp/d4-public-results/run-01 \
  > /root/autodl-tmp/d4-public-results/run-01-launch.log 2>&1 < /dev/null &
echo $! > /root/autodl-tmp/d4-public-results/run-01.pid
```

顺序：RoPE GPU 短测 → HeterCSI GPU 短测 → RoPE 全量 → HeterCSI 全量 → 五模型结果合表。任何一步失败即停止；原始报告不会被覆盖。GPU 短测必须匹配已存 CPU 逐样本参考值（允许记录在配置流程中的数值误差），且隐藏真值扰动不改变预测。

每 200 个样本更新模型日志和 JSON 的 `progress`。查看：

```bash
tail -n 15 /root/autodl-tmp/d4-public-results/run-01-launch.log
tail -n 15 /root/autodl-tmp/d4-public-results/run-01/rope-full.log
tail -n 15 /root/autodl-tmp/d4-public-results/run-01/heter-full.log
```

结束时应同时具备：

- `rope-full.json`、`heter-full.json`：`complete=true`，四任务各 2000 分数，完整 NMSE/NMSE(dB)，权重/源码/数据指纹。
- 两份短测 JSON：`smoke_reference_check.passed=true`。
- `five-model-summary.md`：复核逐样本均值后生成的五模型、双目标结果表。

SSH 断开后 nohup 进程可继续；实例关机后进程停止，已落盘结果是否保留取决于平台磁盘策略。完成后将原始 JSON、日志、结果表与哈希备份回当前本机目录，再报告正式数值。失败重试使用新结果目录；该入口不把中断的局部均值冒充完整测试。

## 版本与解释

- Adaptive 3D-RoPE：`proposed_std_only/checkpoint-149.pth`，150-epoch 配置；校准 buffers 保持冻结。
- HeterCSI：作者公开 bucket-40 checkpoint-149，保存配置 epochs=200；与论文最终轮次对应关系尚未确定。
- 两者目前只核实到 2026 arXiv 预印本；预训练列表均出现 D4，尚不能承诺本项目 D4 完全未见。
- 天线维掩码是额外统一任务；8 样本结果中两者误差较高，仍完整报告结果。
- 不把不同模型的训练数据规模差异归因于纯架构效果，不把微调成绩混入本次冻结权重结果。
