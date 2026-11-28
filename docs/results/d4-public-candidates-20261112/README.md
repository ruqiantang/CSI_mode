# D4 HeterCSI / Adaptive 3D-RoPE complete results

This directory contains the complete frozen-inference results for the two public
candidates added on 2026-11-12:

- **Adaptive 3D-RoPE**
- **HeterCSI**

The runs use the same 2,000-sample D4 test file, physical masks, 20 dB AWGN,
seed 17, FP32, and batch size 2 as the earlier Full / WiFo / WiFo-2 evaluation.
The five-model table combines these runs with the historical Full, WiFo, and
WiFo-2 reports.

## Result table

See [five-model-summary.md](five-model-summary.md) for the complete table. Each
cell reports linear NMSE followed by the same value in dB.

### Noisy target

| Task | Full | WiFo | WiFo-2 | Adaptive 3D-RoPE | HeterCSI |
|---|---:|---:|---:|---:|---:|
| Temporal 50% | 0.03712002 | 0.04822858 | 0.04936276 | 0.04407936 | 0.03740771 |
| Frequency 50% | 0.09574163 | 0.07556446 | 0.09094033 | 0.06602719 | **0.05013778** |
| Random blocks 85.15625% | 0.12670932 | 0.08589394 | 0.08086984 | 0.06364291 | **0.05067383** |
| Antenna groups 25% | **0.15163814** | 0.93560153 | 0.61521283 | 1.38097036 | 0.97001694 |

### Clean target

| Task | Full | WiFo | WiFo-2 | Adaptive 3D-RoPE | HeterCSI |
|---|---:|---:|---:|---:|---:|
| Temporal 50% | **0.02735188** | 0.03859174 | 0.03973640 | 0.03439380 | 0.02765935 |
| Frequency 50% | 0.08664508 | 0.06625942 | 0.08180836 | 0.05662673 | **0.04057799** |
| Random blocks 85.15625% | 0.11797478 | 0.07674826 | 0.07167438 | 0.05427931 | **0.04118043** |
| Antenna groups 25% | **0.14291645** | 0.93488766 | 0.61122197 | 1.38489256 | 0.96967445 |

Bold marks the lowest NMSE in each row. Lower is better.

## Files

- `rope-full.json`: complete Adaptive 3D-RoPE report with per-sample NMSE,
  model provenance, code hashes, data hash, fixture hashes, and device details.
- `heter-full.json`: corresponding complete HeterCSI report.
- `rope-full.log`, `heter-full.log`: full-test execution logs.
- `rope-smoke.json`, `heter-smoke.json`: short-reference checks before full
  evaluation.
- `rope-smoke.log`, `heter-smoke.log`: short-test logs.
- `five-model-summary.md`: combined Full / WiFo / WiFo-2 /
  Adaptive 3D-RoPE / HeterCSI table.
- `SHA256SUMS`: checksums for the result files in this directory.

## Interpretation and limits

- This is a **frozen public-checkpoint inference comparison**, not a
  reimplementation or retraining of HeterCSI or Adaptive 3D-RoPE.
- Full is trained on D4. The public candidates use released checkpoints
  without D4 fine-tuning in this evaluation.
- The public pretraining manifests include D4-like dataset names, so **D4
  complete-unseen zero-shot status is not verified**. Do not describe these
  rows as strict unseen-D4 zero-shot results.
- `nmse_noisy_target` and `nmse_clean_target` both use the same noisy input;
  they differ only in whether the reference target is noisy or clean.
- NMSE is computed per sample on the physically hidden positions, averaged in
  the linear domain, and then converted to dB.
- The antenna-group task is an additional common-mask evaluation used by this
  project. It is not a published native benchmark for the public candidates.
- Adaptive 3D-RoPE uses the `proposed_std_only/checkpoint-149.pth` checkpoint
  with frozen calibration buffers. HeterCSI uses the public
  `bucket_40dataset_512batch/checkpoint-149.pth` checkpoint. Exact checkpoint
  provenance and hashes are recorded in the full JSON files.

## Original artifacts

The original run directory remains under the locally ignored `runs/` tree:

```text
runs/baseline-comparison/d4-public-20261112-1714/
```

The files copied here are the complete result artifacts; model weights,
datasets, runtime archives, and unrelated deployment files are intentionally
not included in Git.
