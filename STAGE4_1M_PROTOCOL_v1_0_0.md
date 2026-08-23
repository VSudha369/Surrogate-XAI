# Stage 4.1M v1.0.0 — Surrogate Capacity / Fidelity Recovery

## Status and scope

Stage 4.1M is a new, preregistered scientific experiment. It is not a Stage 4M rerun or hotfix. The frozen Stage 4M negative result remains read-only and no Stage 4M student is promoted.

This package implements and validates the protocol. It does not contain canonical results and must not be described as scientifically READY until a canonical Colab run completes Stage 14.

## Frozen predecessor

The executable requires and cryptographically binds all five Stage 4M negative-freeze products:

- `MANYTX_STAGE4M_NEGATIVE_RESULT_FROZEN.txt`
- `MANYTX_STAGE4M_NOT_READY.txt`
- `reports/STAGE4M_FINAL_NEGATIVE_REPORT.md`
- `manifests/STAGE4M_FINAL_NEGATIVE_AUDIT.json`
- `manifests/STAGE4M_NEGATIVE_FREEZE_MANIFEST.json`

It checks the marker-to-manifest-to-output hash chain and these fixed anchors:

- Stage 4M configuration: `78a6437a153f3a764fd3255bd6625bb350e24643611434deca60bbed9a566a80`
- teacher: `ed8698ca9ac6ba813e6d74734ac16987129b0e3079b865f9502974119414aaf4`
- benchmark: `9cce10dcee47c81dad855da3bd5ff845af2b955cee1a0fe03084609560cbd3b9`
- preserved NOT_READY: `c74bf4eeadc3ff368eec9e053fbf90f9b5f7b15735278d033816b923e7d31214`

Stage 13 re-hashes those inputs and aborts if any changed.

## Preregistered capacity variable

Capacity is the only independent variable. Topology, block order, kernels, strides, normalization family, activations, pooling, 64-D student embedding, and 98-class head remain fixed. Widths use deterministic even rounding with minimum 16.

| Candidate | Multiplier | Channels | Deployed parameters | Deployed/teacher | Compression |
|---|---:|---|---:|---:|---:|
| C1 | 0.60 | 20, 38, 78, 154 | 310,532 | 0.3654891400297069 | 2.736059407726096 |
| C2 | 0.70 | 22, 46, 90, 180 | 417,450 | 0.49132920763528765 | 2.0352952449395136 |
| C3 | 0.80 | 26, 52, 102, 206 | 537,908 | 0.6331055489775598 | 1.5795154561746618 |

Every ratio is at most 0.67. Any changed count, order, fourth capacity, or ratio violation aborts before training.

## Fixed objective and training policy

Only Stage 4M K1 is authorized:

`loss = 0.5 * CE + 0.5 * KD`, with `T = 4` and `KD = T² KL(log_softmax(student/T), softmax(teacher/T))`.

Representation and prototype losses, objective search, temperature search, alpha search, architecture search, and initialization from Stage 4 students are forbidden.

The canonical seeds are exactly 42, 123, and 2026. AdamW uses learning rate 0.001 and weight decay 0.0001. The uninterrupted cosine schedule has `T_max=40` and `eta_min=0.00001`. Training/evaluation batches are 256/1024; samples per transmitter are 4. Frozen Stage 2.6M augmentation, AMP overflow handling, gradient clipping at 5, two workers, prefetch factor 2, pinned memory, and persistent workers are retained.

The teacher is always in evaluation mode, has gradients disabled, is excluded from the optimizer, and is state-hashed before and after each candidate/seed run.

## Data and leakage policy

- training: Train Known only
- selection: P0 only
- P1/P2/P3: selected-student diagnostics only after the Stage 10 selection-lock SHA is frozen
- Calibration Unknown: forbidden
- strict zero day and final test: sealed
- Stage 5/XAI: unavailable to this experiment

The six strict counters must remain zero: signal, label, index, score, metric, and selection violations. Any violation aborts.

Authorized local-cache partitions are only `train_known`, `p0`, `p1`, `p2`, and `p3`. The cache is built at `/content/wisig_stage4_1m_local_v1_0_0`. Once activated, Drive training and evaluation signal reads must remain zero.

## Two-phase compute policy

Phase A runs all nine C1/C2/C3 × seed jobs through exactly epoch 15. A candidate survives only when the median of its three seed-level best P0 agreements is at least 0.85. Phase A cannot create READY.

Phase B resumes survivors from the durable epoch-15 model, optimizer, scheduler, GradScaler, RNG, best-metric, and AMP-accounting state. The scheduler is not restarted. Training continues through at most epoch 40, with minimum epoch 20, patience 8 completed epochs, and agreement improvement tolerance 0.002.

Per-seed checkpoint ordering is: maximum P0 agreement; within 0.002, minimum KL; then maximum fixed-98 macro-F1; then earlier epoch.

## Final gates and selection

A capacity passes only if all three seed states are valid and its P0 medians satisfy:

- agreement ≥ 0.90
- accuracy ≥ 0.8193773268
- fixed-98 macro-F1 ≥ 0.8168258758
- deployed/teacher ratio ≤ 0.67
- finite metrics, immutable teacher, zero strict counters, untouched final test

Among passing capacities, the smallest deployed ratio is selected. The frozen tie-break order is smaller parameter count, higher median agreement, agreement tolerance 0.002 then lower median KL, lower agreement standard deviation, higher median F1, and lower width multiplier. If none passes, the decision is `SURROGATE_CAPACITY_RECOVERY_NOT_SUPPORTED_UNDER_FROZEN_STAGE4_1M_V1_0_0` and no widening, retuning, extra seed, or threshold change is allowed.

## Checkpoint and recovery contract

Each candidate/seed directory contains `latest.pt`, `best.pt`, `history.csv`, and `epoch_status.json`. A durable checkpoint is written after every completed epoch and binds the configuration, teacher, benchmark, cache identity, runtime policy, architecture, objective, candidate, and seed. It includes model, optimizer, scheduler, GradScaler, CPU/CUDA RNG, best metrics, exposure SHA, and AMP accounting.

The trusted boundary is the last completed epoch. An interrupted epoch is deterministically replayed. CPU RNG tensors are migrated safely before restore. Phase B rejects a non-survivor, pre-epoch-15 state, or scheduler state inconsistent with the completed epoch.

A lightweight heartbeat is written every 25 batches with phase/candidate/seed/epoch/batch progress, elapsed time, total/CE/KD losses, optimizer/AMP counts, learning rate, last completed epoch, latest checkpoint path, and timestamp. The heartbeat is not a full checkpoint.

## Stage transaction

Stages 00–03 are preflight-only. Stages 04–05 establish authorized local data and teacher-target caches. Stages 06–10 perform the two-phase P0-only experiment and immutable capacity selection. Stage 11 runs diagnostics only after selection lock. Stages 12–13 freeze compression and safety evidence. Stage 14 writes exactly one of READY or NOT_READY.

The planned Drive output root is:

`MANYTX_ZERO_DAY_BRANCH_v1.0.3/06b_surrogate_capacity_recovery`

No Stage 4.1M write is authorized under `06_surrogate_kd`.

## Commands

Validation (no training):

```bash
python -u validate_stage4_1m_capacity_recovery_v1_0_0.py
```

Preflight (Stages 00–03 only):

```bash
python -u Stage4_1M_Colab_Launcher_v1_0_0.py --repository-root /content/Surrogate-XAI --preflight
```

Local cache preparation (after preflight):

```bash
python -u Stage4_1M_Colab_Launcher_v1_0_0.py --repository-root /content/Surrogate-XAI --prepare-local-cache
```

Canonical resumable run:

```bash
python -u Stage4_1M_Colab_Launcher_v1_0_0.py --repository-root /content/Surrogate-XAI --resume
```
