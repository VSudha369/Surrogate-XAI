# Stage 4M v1.0.0 Final Negative-Result Freeze

This additive utility audits and freezes the completed Stage 4M negative result. It does not
change the Stage 4M scientific protocol or transform the negative result into a READY result.

The executable is intentionally standalone and standard-library-only. It does not import the
Stage 4M pipeline, PyTorch, NumPy, pandas, or subprocess. Checkpoint files are treated as opaque
bytes and SHA-256 hashed; they are never deserialized. No signal array is opened and no model
forward pass, training, evaluation, latency benchmark, XAI, or Stage 4.1M action exists.

## Frozen decision

The only accepted terminal decision is:

`SURROGATE_HYPOTHESIS_NOT_SUPPORTED_UNDER_FROZEN_STAGE4M_V1_0_0`

K0 may be described as the best observed failed arm. It is never described as selected,
passing, promoted, canonical, or READY.

## Immutable inputs

`Stage4M_Final_Negative_Freeze_v1_0_0.py` requires and hashes:

- the existing `MANYTX_STAGE4M_NOT_READY.txt` and Stage 08 failure record;
- final I/O and all six strict-access counters;
- Stage 01, 03, 04, 05, 06, and 07 checkpoint manifests;
- frozen architecture, KD objective, training-target, predecessor, teacher-equivalence,
  local-I/O, local-data-identity, resume-migration, and RNG-restore metadata;
- K0-K3 P0 result tables;
- `latest.pt`, `best.pt`, and `history.csv` for every K0-K3 × seed 42/123/2026 job.

The audit verifies the frozen configuration, teacher, and benchmark SHA-256 values; all Stage
04-07 PASS states; all 12 jobs and all 480 history epochs; P0 row-to-`best.pt` SHA binding;
teacher immutability; finite P0 metrics; exact recomputed medians; architecture compression;
Drive I/O counters; zero strict counters; and absence of any canonical student or positive-path
Stage 08-12 output.

## Deterministic outputs

Only these four files are created under `06_surrogate_kd`:

- `reports/STAGE4M_FINAL_NEGATIVE_REPORT.md`
- `manifests/STAGE4M_FINAL_NEGATIVE_AUDIT.json`
- `manifests/STAGE4M_NEGATIVE_FREEZE_MANIFEST.json`
- `MANYTX_STAGE4M_NEGATIVE_RESULT_FROZEN.txt`

The scientific payload contains no volatile timestamps. The manifest declares its two necessary
hash exclusions (itself and the marker that records its hash). Repeating the command against
unchanged inputs reproduces identical output bytes and hashes.

`MANYTX_STAGE4M_NOT_READY.txt` is read before output creation and checked again afterward. It is
never opened for writing. `MANYTX_STAGE4M_READY.txt` is forbidden and is never created.

## Colab validation and execution

Mount Drive in the parent notebook cell, clone `codex/stage4m`, and check out the reviewed commit
before running these commands. The canonical branch root is:

```text
/content/drive/MyDrive/colab files /Surrogate-XAI/project_root/MANYTX_ZERO_DAY_BRANCH_v1.0.3
```

Run the validator, including a real read-only Drive audit:

```bash
python -u validate_stage4m_final_negative_freeze_v1_0_0.py \
  --canonical-stage4m-root "/content/drive/MyDrive/colab files /Surrogate-XAI/project_root/MANYTX_ZERO_DAY_BRANCH_v1.0.3/06_surrogate_kd"
```

Optionally repeat only the real audit without writing outputs:

```bash
python -u Stage4M_Final_Negative_Freeze_v1_0_0.py \
  --branch-root "/content/drive/MyDrive/colab files /Surrogate-XAI/project_root/MANYTX_ZERO_DAY_BRANCH_v1.0.3" \
  --verify-only
```

Create the deterministic negative freeze:

```bash
python -u Stage4M_Final_Negative_Freeze_v1_0_0.py \
  --branch-root "/content/drive/MyDrive/colab files /Surrogate-XAI/project_root/MANYTX_ZERO_DAY_BRANCH_v1.0.3"
```

A successful audit prints `STAGE4M_FINAL_NEGATIVE_AUDIT_PASS`. A successful freeze prints
`MANYTX_STAGE4M_NEGATIVE_RESULT_FROZEN`. Any invariant failure aborts before writing freeze
outputs and never changes the existing NOT_READY evidence.
