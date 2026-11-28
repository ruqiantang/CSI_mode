# WiFo UPA Spatial Extension

This research project evaluates and documents an extension of WiFo for
UPA-aware CSI prediction and partial-array reconstruction.

## Current Finding

The proposed model is feasible as a first research prototype:

- The official WiFo implementation embeds the flattened antenna dimension with a
  `Conv3d` kernel of `(t_patch_size, patch_size, patch_size)`, so both the
  frequency and antenna dimensions are convolved locally.
- Replacing that with a shared single-antenna time-frequency `Conv2d`,
  followed by a UPA-aware Transformer, is a coherent structural change.
- The central narrative is **antenna-independent time-frequency embedding plus
  a geometry-aware UPA Transformer**. The change is not merely a new positional
  encoding: spatial modeling moves from the convolutional embedding to the
  Transformer.
- The main cost is sequence length. WiFo's antenna patching divides the number
  of antenna positions by four, while the proposed model keeps one token per
  antenna position. Attention matrix size therefore grows by approximately
  sixteen times for the same CSI size.
- The public WiFo repository mainly provides inference and evaluation code;
  its `TrainLoop.run_loop()` method invokes evaluation and does not implement
  the full pre-training loop described in the paper. This repository supplies
  its own training loop in `scripts/pretrain.py` and `src/wifo_upa/train.py`;
  that does not mean the full formal experiment has already been validated.
- Relative-position lookup clamping is an engineering fallback, not the claimed
  generalization mechanism. The main zero-shot experiments must stay within the
  relative-distance range covered by the trained bias tables.
- Spatial visibility is defined over antenna elements, not over time-frequency
  tokens. At least half of the UPA elements must remain visible.
- Training must support both `task_schedule="sample"` for efficient structural
  validation and `task_schedule="sequential"` for a strict WiFo-style
  comparison in which all four tasks are run on each batch.

## Project Contents

- `src/wifo_upa/`: V1 implementation of antenna-independent TF embedding,
  4D/control positional encodings, structured masks, UPA relative bias,
  training, evaluation, and the WiFo-like baseline.
- `configs/`: base, Small, Little, and frozen A/B/C/D/Full ablation variants.
- `tests/`: geometry, embedding, PE, mask, attention, model, baseline,
  evaluation, training-loop, and D1-D19 dataset-shape contracts.
- `scripts/`: ablation and dataset download entry points.
- `scripts/pretrain.py`: mixed-dataset lazy-HDF5 pretraining with resumable
  atomic checkpoints, optional gradient accumulation, full validation, and shape-safe batches.
- `scripts/d4_full_run.py`: plan-only-by-default preparation, CUDA preflight,
  single-seed D4 Full Base training, resume, and full inference stages.
- `scripts/verify_cuda.py`: required CUDA forward/backward and AMP check.
- `scripts/evaluate_checkpoint.py`: task-specific checkpoint evaluation.
- `scripts/run_public_split_pilot.py`: deterministic train/validation/test
  split on the public D17 test file for early same-distribution comparison.
- `scripts/run_formal_pilot.py`: controlled pilot using official
  train/validation files and a held-out test file.
- `scripts/run_campaign.py`: reproducible multi-variant, multi-seed ablation
  campaign with JSON metrics.
- `docs/model-spec.md`: complete tensor, token, positional-encoding, bias,
  masking, decoder, and loss specification.
- `docs/source-audit.md`: comparison of the proposed design against the official
  WiFo paper and repository.
- `docs/experiment-plan.md`: ablations, training schedule, evaluation metrics,
  and compute budget.
- `docs/references.md`: canonical links for the paper, source commit, datasets,
  and pretrained weights.
- `docs/implementation-plan-v1.md`: frozen v1 repository layout, APIs,
  ablation variants, development order, and acceptance criteria.
- `docs/tensor-contract.md`: frozen complex CSI, token, patch, mask, PE, and
  metric contracts.
- `docs/verification.md`: current automated, real-data, AMP, and unverified
  platform status.
- `docs/execution-runbook.md`: CUDA, public-data, checkpoint, zero-shot, and
  formal-training procedures.
- `docs/public-split-pilot.md`: public-test-only split pilot and its current
  result.
- `docs/formal-pilot.md`: official D4 train/validation to held-out D17 pilot.
- `docs/ablation-campaign.md`: reduced six-variant, three-seed ablation on
  official D1 and D4 data.
- `docs/results/d4-public-candidates-20261112/`: complete 2,000-sample D4
  frozen-inference artifacts for Adaptive 3D-RoPE and HeterCSI, including the
  combined Full / WiFo / WiFo-2 / Adaptive 3D-RoPE / HeterCSI result table.

## Quick Verification

For the requested single D4 run, start with `docs/d4-full-training-runbook.md`.
The default is physical batch 128 with no gradient accumulation; smaller batches
with accumulation are an explicit fallback, never an automatic downgrade.
Run `python scripts/d4_full_run.py` to print the plan without downloading or training.
The broader multi-dataset handoff remains in `docs/gpu-rental-readiness.md`.
See `docs/training-completeness-audit.md` for the earlier reduced D4 runs,
optional cross-batch gradient accumulation, and the implemented 20 dB
input/target noise protocol. Historical noise-free runs require an explicit
`noise_snr_db: null`; their results must not be mixed with new noisy runs.

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest
.venv/bin/python -m wifo_upa.smoke_test
```

## Scope

This repository contains documentation and an independent V1 reference
implementation. It does not copy modified WiFo source code and does not contain
simulation datasets, TensorBoard logs, or model checkpoints. The official source
audit is based on repository commit
`a0889e124aeb9dcc423fc37e6796f77c7c4f7f24`.

The repository is public, but no open-source license is added while the
research result and publication plan are being settled.
