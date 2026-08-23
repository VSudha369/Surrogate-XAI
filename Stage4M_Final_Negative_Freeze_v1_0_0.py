#!/usr/bin/env python3
"""Metadata-only final negative-result audit/freeze for ManyTx Stage 4M v1.0.0.

This executable deliberately has no ML/runtime imports.  It reads JSON/CSV/text
metadata, hashes opaque checkpoint bytes without deserializing them, and writes
four deterministic negative-freeze records.  It never imports or invokes the
Stage 4M training pipeline.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import statistics
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple


STAGE4M_VERSION = "1.0.0"
CANONICAL_BRANCH = "MANYTX_ZERO_DAY_BRANCH_v1.0.3"
STAGE4M_DIRECTORY = "06_surrogate_kd"
EXPECTED_CONFIGURATION_SHA256 = "78a6437a153f3a764fd3255bd6625bb350e24643611434deca60bbed9a566a80"
EXPECTED_TEACHER_SHA256 = "ed8698ca9ac6ba813e6d74734ac16987129b0e3079b865f9502974119414aaf4"
EXPECTED_BENCHMARK_SHA256 = "9cce10dcee47c81dad855da3bd5ff845af2b955cee1a0fe03084609560cbd3b9"
EXPECTED_TEACHER_PARAMETERS = 849_634
EXPECTED_STUDENT_PARAMETERS = 216_482
EXPECTED_PARAMETER_RATIO = EXPECTED_STUDENT_PARAMETERS / EXPECTED_TEACHER_PARAMETERS
MAX_PARAMETER_RATIO = 0.40
EXPECTED_STAGING_READS = 646_243
EXPECTED_EPOCHS_PER_JOB = 40
EXPECTED_JOB_COUNT = 12
EXPECTED_TOTAL_EPOCHS = 480
AGREEMENT_GATE = 0.90
ARMS = ("K0", "K1", "K2", "K3")
SEEDS = (42, 123, 2026)
NEGATIVE_DECISION = "SURROGATE_HYPOTHESIS_NOT_SUPPORTED_UNDER_FROZEN_STAGE4M_V1_0_0"
STRICT_COUNTER_KEYS = (
    "stage35_strict_signal_read_violations",
    "stage35_strict_label_read_violations",
    "stage35_strict_index_read_violations",
    "stage35_strict_score_read_violations",
    "stage35_strict_metric_read_violations",
    "stage35_strict_selection_violations",
)
EXPECTED_MEDIANS: Dict[str, Dict[str, float]] = {
    "K0": {"accuracy": 0.8132272428644427, "f1": 0.8182467815757339,
           "agreement": 0.8333746790885925, "kl": 0.3294645845890045},
    "K1": {"accuracy": 0.8040148915979268, "f1": 0.8123590686352674,
           "agreement": 0.8163807392120361, "kl": 0.38562580943107605},
    "K2": {"accuracy": 0.8023067377180816, "f1": 0.8126072701459339,
           "agreement": 0.8170961141586304, "kl": 0.38749974966049194},
    "K3": {"accuracy": 0.7994306153733849, "f1": 0.8074764834369973,
           "agreement": 0.8135046362876892, "kl": 0.40633973479270935},
}

FIXED_SOURCE_PATHS = (
    "MANYTX_STAGE4M_NOT_READY.txt",
    "manifests/STAGE4M_FAILURE.json",
    "manifests/STAGE4M_IO_COUNTERS.json",
    "manifests/STAGE_01_CHECKPOINT.json",
    "manifests/STAGE_03_CHECKPOINT.json",
    "manifests/STAGE_04_CHECKPOINT.json",
    "manifests/STAGE_05_CHECKPOINT.json",
    "manifests/STAGE_06_CHECKPOINT.json",
    "manifests/STAGE_07_CHECKPOINT.json",
    "manifests/STUDENT_ARCHITECTURE_FREEZE.json",
    "manifests/KD_OBJECTIVE_POLICY.json",
    "manifests/TRAINING_TARGET_POLICY.json",
    "manifests/STAGE4M_PREDECESSOR_LOCK.json",
    "manifests/STAGE3M_STAGE4M_TEACHER_EQUIVALENCE.json",
    "manifests/STAGE4M_LOCAL_IO_POLICY.json",
    "manifests/STAGE4M_LOCAL_DATA_IDENTITY.json",
    "manifests/STAGE4M_RESUME_PROVENANCE_MIGRATION.json",
    "manifests/STAGE4M_RNG_RESTORE_COMPATIBILITY_v1_0_3.json",
)

OUTPUT_PATHS = (
    "reports/STAGE4M_FINAL_NEGATIVE_REPORT.md",
    "manifests/STAGE4M_FINAL_NEGATIVE_AUDIT.json",
    "manifests/STAGE4M_NEGATIVE_FREEZE_MANIFEST.json",
    "MANYTX_STAGE4M_NEGATIVE_RESULT_FROZEN.txt",
)

FORBIDDEN_POSITIVE_PATHS = (
    "MANYTX_STAGE4M_READY.txt",
    "manifests/STAGE_08_CHECKPOINT.json",
    "manifests/STAGE_09_CHECKPOINT.json",
    "manifests/STAGE_10_CHECKPOINT.json",
    "manifests/STAGE_11_CHECKPOINT.json",
    "manifests/STAGE_12_CHECKPOINT.json",
    "manifests/CANONICAL_SURROGATE_SELECTION.json",
    "manifests/CANONICAL_SURROGATE_SELECTION_LOCK.json",
    "manifests/STAGE4M_FINAL_STATUS.json",
    "manifests/STAGE4M_HASH_MANIFEST.json",
    "tables/KD_SEED_RESULTS.csv",
    "tables/KD_ARM_SUMMARY.csv",
    "tables/KNOWN_DOMAIN_FIDELITY.csv",
    "tables/REPRESENTATION_FIDELITY.csv",
    "tables/ZD_CALIBRATED_DIAGNOSTIC.csv",
    "reports/Stage4M_Surrogate_KD_Report.md",
    "performance/SURROGATE_COMPRESSION_SUMMARY.json",
    "performance/PRELIMINARY_LATENCY.csv",
    "publication/Stage4M_tables.xlsx",
    "publication/Stage4M_report.pdf",
)


class AuditAbort(RuntimeError):
    """A frozen-evidence invariant failed."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AuditAbort(message)


def read_json(path: Path) -> Dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise AuditAbort(f"Unreadable JSON: {path}: {exc}") from exc
    require(isinstance(value, dict), f"JSON root must be an object: {path}")
    return value


def bool_true(value: Any) -> bool:
    return value is True or (isinstance(value, str) and value.strip().lower() == "true") or value == 1


def finite_float(value: Any, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise AuditAbort(f"Non-numeric {label}: {value!r}") from exc
    require(math.isfinite(number), f"Non-finite {label}: {value!r}")
    return number


def source_paths() -> List[str]:
    paths = list(FIXED_SOURCE_PATHS)
    paths.extend(f"tables/{arm}_P0_RESULTS.csv" for arm in ARMS)
    for arm in ARMS:
        for seed in SEEDS:
            paths.extend(
                f"checkpoints/{arm}/seed_{seed}/{name}"
                for name in ("latest.pt", "best.pt", "history.csv")
            )
    return paths


def locate_stage4m_root(branch_root: str | None, stage4m_root: str | None) -> Tuple[Path, Path]:
    if stage4m_root:
        output = Path(stage4m_root).expanduser().resolve()
        branch = output.parent
    elif branch_root:
        branch = Path(branch_root).expanduser().resolve()
        output = branch / STAGE4M_DIRECTORY
    else:
        search_root = Path("/content/drive/MyDrive")
        require(search_root.is_dir(), "Google Drive is not mounted; pass --branch-root or --stage4m-root")
        candidates = sorted(
            path for path in search_root.rglob(CANONICAL_BRANCH)
            if (path / STAGE4M_DIRECTORY / "MANYTX_STAGE4M_NOT_READY.txt").is_file()
        )
        require(len(candidates) == 1, f"Expected exactly one canonical branch root, found: {candidates}")
        branch, output = candidates[0].resolve(), (candidates[0] / STAGE4M_DIRECTORY).resolve()
    require(output.name == STAGE4M_DIRECTORY, f"Stage 4M root must end in {STAGE4M_DIRECTORY}: {output}")
    require(output.is_dir(), f"Stage 4M root not found: {output}")
    return branch, output


def relative_bound_path(raw: str, root: Path) -> Path | None:
    normalized = raw.replace("\\", "/")
    token = f"/{STAGE4M_DIRECTORY}/"
    if token in normalized:
        suffix = normalized.split(token, 1)[1]
        return root / Path(suffix)
    candidate = Path(raw)
    if not candidate.is_absolute():
        return root / candidate
    return None


def verify_bound_stage_outputs(payload: Mapping[str, Any], root: Path, stage: int) -> int:
    rows = payload.get("outputs")
    require(isinstance(rows, list) and rows, f"Stage {stage:02d} checkpoint has no bound outputs")
    checked = 0
    for row in rows:
        require(isinstance(row, dict), f"Malformed Stage {stage:02d} output row")
        path = relative_bound_path(str(row.get("path", "")), root)
        if path is None:
            continue
        require(path.is_file(), f"Stage {stage:02d} bound output missing: {path}")
        require(sha256_file(path) == row.get("sha256"), f"Stage {stage:02d} bound output SHA mismatch: {path}")
        if row.get("bytes") is not None:
            require(path.stat().st_size == int(row["bytes"]), f"Stage {stage:02d} bound output size mismatch: {path}")
        checked += 1
    require(checked > 0, f"Stage {stage:02d} checkpoint binds no Stage 4M outputs")
    return checked


def parse_p0_table(path: Path, arm: str) -> List[Dict[str, Any]]:
    try:
        rows = list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8"))))
    except Exception as exc:
        raise AuditAbort(f"Unreadable P0 table: {path}: {exc}") from exc
    require(len(rows) == 3, f"{arm} must contain exactly three P0 rows")
    required = {
        "arm", "seed", "partition", "student_accuracy", "student_fixed98_macro_f1",
        "teacher_student_top1_agreement", "teacher_student_kl", "best_checkpoint_sha256",
        "teacher_immutable",
    }
    require(required.issubset(rows[0]), f"{arm} P0 table missing required columns")
    parsed: List[Dict[str, Any]] = []
    seen = set()
    for raw in rows:
        for key, value in raw.items():
            require(value is not None, f"Missing value in {arm} column {key}")
            require(str(value).strip().lower() not in {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"},
                    f"NaN/Inf in {arm} column {key}")
        non_numeric = {"arm", "partition", "best_checkpoint_sha256", "teacher_immutable"}
        for key, value in raw.items():
            if key not in non_numeric and str(value).strip() != "":
                finite_float(value, f"{arm}.{key}")
        require(raw["arm"] == arm, f"Wrong arm in {arm} table: {raw['arm']}")
        require(raw["partition"].lower() == "p0", f"Non-P0 selection evidence in {arm}")
        seed = int(finite_float(raw["seed"], f"{arm}.seed"))
        require(seed in SEEDS and seed not in seen, f"Unexpected/duplicate seed in {arm}: {seed}")
        seen.add(seed)
        require(bool_true(raw["teacher_immutable"]), f"teacher_immutable is not true for {arm}/seed={seed}")
        values = {
            "arm": arm,
            "seed": seed,
            "accuracy": finite_float(raw["student_accuracy"], f"{arm}.accuracy"),
            "f1": finite_float(raw["student_fixed98_macro_f1"], f"{arm}.f1"),
            "agreement": finite_float(raw["teacher_student_top1_agreement"], f"{arm}.agreement"),
            "kl": finite_float(raw["teacher_student_kl"], f"{arm}.kl"),
            "best_checkpoint_sha256": raw["best_checkpoint_sha256"].strip(),
        }
        for name, value in values.items():
            if isinstance(value, float):
                require(math.isfinite(value), f"Non-finite {arm}.{name}")
        parsed.append(values)
    require(seen == set(SEEDS), f"{arm} seed set mismatch: {sorted(seen)}")
    return sorted(parsed, key=lambda row: row["seed"])


def verify_history(path: Path, arm: str, seed: int) -> int:
    try:
        rows = list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8"))))
    except Exception as exc:
        raise AuditAbort(f"Unreadable history: {path}: {exc}") from exc
    require(rows and "epoch" in rows[0], f"History has no epoch column: {arm}/seed={seed}")
    epochs = [int(finite_float(row["epoch"], f"{arm}/seed={seed}.epoch")) for row in rows]
    require(epochs == list(range(1, EXPECTED_EPOCHS_PER_JOB + 1)),
            f"History is not a complete 1..{EXPECTED_EPOCHS_PER_JOB} epoch sequence: {arm}/seed={seed}")
    for row in rows:
        for key, value in row.items():
            require(value is not None and str(value).strip().lower() not in {
                "nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"
            }, f"NaN/Inf/missing value in history {arm}/seed={seed}, column={key}")
    return len(rows)


def verify_provenance_value(payload: Mapping[str, Any], keys: Sequence[str], expected: str, label: str) -> None:
    found = [payload[key] for key in keys if key in payload]
    require(found, f"Missing {label} provenance field")
    require(all(value == expected for value in found), f"{label} provenance mismatch: {found}")


def verify_no_positive_path(root: Path) -> None:
    present = [relative for relative in FORBIDDEN_POSITIVE_PATHS if (root / relative).exists()]
    canonical = root / "checkpoints" / "canonical"
    if canonical.is_dir():
        present.extend(str(path.relative_to(root)).replace("\\", "/") for path in canonical.rglob("*") if path.is_file())
    require(not present, f"Canonical/positive-path Stage 08-12 artifacts exist: {sorted(set(present))}")


def verify_marker_and_failure(root: Path) -> bytes:
    marker_path = root / "MANYTX_STAGE4M_NOT_READY.txt"
    marker = marker_path.read_bytes()
    try:
        text = marker.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise AuditAbort("NOT_READY marker is not UTF-8") from exc
    lines = text.splitlines()
    require(lines and lines[0] == "MANYTX_STAGE4M_NOT_READY", "NOT_READY marker header mismatch")
    require(NEGATIVE_DECISION in text, "NOT_READY marker lacks exact frozen negative decision")
    failure = read_json(root / "manifests" / "STAGE4M_FAILURE.json")
    require(failure.get("stage") == 8, "Failure manifest is not a Stage 08 termination")
    require(failure.get("status") == "MANYTX_STAGE4M_NOT_READY", "Failure status mismatch")
    require(failure.get("failure_class") == "SCIENTIFIC_ABORT", "Failure class is not SCIENTIFIC_ABORT")
    require(failure.get("error_type") == "ScientificAbort" or failure.get("exception_type") == "ScientificAbort",
            "Failure exception type is not ScientificAbort")
    require(failure.get("error") == NEGATIVE_DECISION and failure.get("message") == NEGATIVE_DECISION,
            "Failure manifest decision mismatch")
    return marker


def audit_stage4m(root: Path) -> Dict[str, Any]:
    root = root.resolve()
    missing = [relative for relative in source_paths() if not (root / relative).is_file()]
    require(not missing, f"Required source artifacts missing: {missing}")
    marker_before = verify_marker_and_failure(root)
    verify_no_positive_path(root)

    input_files = {
        relative: {"bytes": (root / relative).stat().st_size, "sha256": sha256_file(root / relative)}
        for relative in sorted(source_paths())
    }

    stage_checks: Dict[str, Any] = {}
    for stage in (1, 3, 4, 5, 6, 7):
        payload = read_json(root / "manifests" / f"STAGE_{stage:02d}_CHECKPOINT.json")
        require(payload.get("stage") == stage and payload.get("status") == "PASS",
                f"Stage {stage:02d} checkpoint is not PASS")
        require(payload.get("pipeline_version") == STAGE4M_VERSION, f"Stage {stage:02d} version mismatch")
        require(payload.get("configuration_sha256") == EXPECTED_CONFIGURATION_SHA256,
                f"Stage {stage:02d} scientific configuration SHA mismatch")
        require(payload.get("teacher_sha256") == EXPECTED_TEACHER_SHA256,
                f"Stage {stage:02d} teacher SHA mismatch")
        require(payload.get("benchmark_sha256") == EXPECTED_BENCHMARK_SHA256,
                f"Stage {stage:02d} benchmark SHA mismatch")
        bound = verify_bound_stage_outputs(payload, root, stage)
        stage_checks[f"stage_{stage:02d}"] = {"status": "PASS", "bound_outputs_verified": bound}

    architecture = read_json(root / "manifests" / "STUDENT_ARCHITECTURE_FREEZE.json")
    require(architecture.get("status") == "PASS", "Student architecture freeze is not PASS")
    require(architecture.get("teacher_parameter_count") == EXPECTED_TEACHER_PARAMETERS, "Teacher parameter count mismatch")
    require(architecture.get("deployed_parameter_count") == EXPECTED_STUDENT_PARAMETERS, "Student parameter count mismatch")
    ratio = finite_float(architecture.get("deployed_to_teacher_ratio"), "deployed_to_teacher_ratio")
    require(math.isclose(ratio, EXPECTED_PARAMETER_RATIO, rel_tol=0.0, abs_tol=1e-15), "Student/teacher ratio mismatch")
    require(ratio <= MAX_PARAMETER_RATIO, "Student compression ratio exceeds 0.40")

    predecessor = read_json(root / "manifests" / "STAGE4M_PREDECESSOR_LOCK.json")
    equivalence = read_json(root / "manifests" / "STAGE3M_STAGE4M_TEACHER_EQUIVALENCE.json")
    require(predecessor.get("status") == "PASS", "Stage 4M predecessor lock is not PASS")
    verify_provenance_value(predecessor, ("teacher_sha256", "canonical_teacher_sha256"),
                            EXPECTED_TEACHER_SHA256, "teacher SHA")
    verify_provenance_value(predecessor, ("benchmark_sha256", "canonical_benchmark_sha256"),
                            EXPECTED_BENCHMARK_SHA256, "benchmark SHA")
    require(equivalence.get("status") == "PASS", "Stage 3M/4M teacher equivalence is not PASS")
    verify_provenance_value(equivalence, ("teacher_sha256", "canonical_teacher_sha256"),
                            EXPECTED_TEACHER_SHA256, "teacher SHA")
    partition_rows = equivalence.get("partitions")
    require(isinstance(partition_rows, list), "Teacher equivalence partition evidence is missing")
    require({row.get("partition") for row in partition_rows if isinstance(row, dict)} == {"p0", "p1", "p2", "p3"},
            "Teacher equivalence partition set mismatch")
    for row in partition_rows:
        require(all(row.get(key) is True for key in (
            "row_count_equal", "global_indices_exact", "labels_exact", "predictions_exact",
        )), f"Teacher equivalence evidence failed for {row.get('partition')}")

    objective = read_json(root / "manifests" / "KD_OBJECTIVE_POLICY.json")
    require(objective.get("version") == STAGE4M_VERSION and objective.get("weight_search") is False
            and objective.get("temperature_search") is False, "KD objective policy was not frozen")
    require(set(objective.get("arms", {})) == set(ARMS), "KD objective policy arm set mismatch")
    target = read_json(root / "manifests" / "TRAINING_TARGET_POLICY.json")
    require(target.get("training_partition") == "train_known" and target.get("teacher_targets_detached") is True,
            "Training target policy mismatch")
    local_io_policy = read_json(root / "manifests" / "STAGE4M_LOCAL_IO_POLICY.json")
    require(local_io_policy.get("ordinary_training_drive_signal_reads_allowed") is False,
            "Local I/O policy permits ordinary training reads from Drive")
    require(local_io_policy.get("strict_cache_allowed") is False,
            "Local I/O policy permits strict-data caching")
    forbidden_partitions = set(local_io_policy.get("forbidden_partitions", []))
    require({"strict_zero_day_test", "strict_zero_day_shift_test", "final_zero_day"}.issubset(forbidden_partitions),
            "Local I/O policy does not structurally forbid strict/final partitions")

    io_payload = read_json(root / "manifests" / "STAGE4M_IO_COUNTERS.json")
    counters = io_payload.get("counters", {})
    require(counters.get("training_signal_reads_drive") == 0, "Training signal Drive reads are non-zero")
    require(counters.get("evaluation_signal_reads_drive") == 0, "Evaluation signal Drive reads are non-zero")
    require(counters.get("staging_signal_reads_drive") == EXPECTED_STAGING_READS,
            f"Staging Drive reads must equal {EXPECTED_STAGING_READS}")
    strict = io_payload.get("strict_counters", {})
    require(set(strict) == set(STRICT_COUNTER_KEYS), "Strict counter key set mismatch")
    require(all(strict[key] == 0 for key in STRICT_COUNTER_KEYS), "One or more strict counters are non-zero")
    failure = read_json(root / "manifests" / "STAGE4M_FAILURE.json")
    require(failure.get("strict_counters") == strict, "Failure and final I/O strict counters disagree")

    rows_by_arm: Dict[str, List[Dict[str, Any]]] = {}
    medians: Dict[str, Dict[str, float]] = {}
    total_epochs = 0
    for arm in ARMS:
        rows = parse_p0_table(root / "tables" / f"{arm}_P0_RESULTS.csv", arm)
        rows_by_arm[arm] = rows
        calculated = {
            metric: float(statistics.median(row[metric] for row in rows))
            for metric in ("accuracy", "f1", "agreement", "kl")
        }
        require(calculated["agreement"] < AGREEMENT_GATE,
                f"{arm} median agreement unexpectedly meets/exceeds frozen gate {AGREEMENT_GATE}")
        for metric, expected in EXPECTED_MEDIANS[arm].items():
            require(math.isclose(calculated[metric], expected, rel_tol=0.0, abs_tol=1e-12),
                    f"{arm} median {metric} mismatch: {calculated[metric]} != {expected}")
        medians[arm] = calculated
        for row in rows:
            seed = row["seed"]
            best = root / "checkpoints" / arm / f"seed_{seed}" / "best.pt"
            require(sha256_file(best) == row["best_checkpoint_sha256"],
                    f"P0 row is not bound to best.pt: {arm}/seed={seed}")
            total_epochs += verify_history(root / "checkpoints" / arm / f"seed_{seed}" / "history.csv", arm, seed)
    require(total_epochs == EXPECTED_TOTAL_EPOCHS, f"Completed epoch count mismatch: {total_epochs}")

    best_observed = max(ARMS, key=lambda arm: (medians[arm]["agreement"], -medians[arm]["kl"]))
    require(best_observed == "K0", f"Unexpected best observed failed arm: {best_observed}")
    require(marker_before == (root / "MANYTX_STAGE4M_NOT_READY.txt").read_bytes(),
            "NOT_READY marker changed during audit")

    return {
        "audit_marker": "STAGE4M_FINAL_NEGATIVE_AUDIT_PASS",
        "stage4m_version": STAGE4M_VERSION,
        "scientific_result": NEGATIVE_DECISION,
        "training_complete": True,
        "arm_seed_jobs_complete": "12/12",
        "maximum_budget_epochs_completed": "480/480",
        "configuration_sha256": EXPECTED_CONFIGURATION_SHA256,
        "teacher_sha256": EXPECTED_TEACHER_SHA256,
        "benchmark_sha256": EXPECTED_BENCHMARK_SHA256,
        "stage_checkpoints": stage_checks,
        "arm_seed_coverage": {arm: list(SEEDS) for arm in ARMS},
        "arm_medians": medians,
        "best_observed_failed_arm": "K0",
        "best_observed_arm_is_selected": False,
        "passing_arms": [],
        "canonical_student": "NONE",
        "architecture": {
            "teacher_parameter_count": EXPECTED_TEACHER_PARAMETERS,
            "deployed_student_parameter_count": EXPECTED_STUDENT_PARAMETERS,
            "deployed_to_teacher_ratio": ratio,
            "maximum_ratio": MAX_PARAMETER_RATIO,
        },
        "io_counters": {
            "training_signal_reads_drive": counters["training_signal_reads_drive"],
            "evaluation_signal_reads_drive": counters["evaluation_signal_reads_drive"],
            "staging_signal_reads_drive": counters["staging_signal_reads_drive"],
        },
        "strict_counters": strict,
        "strict_access_violations": 0,
        "final_test_accessed": False,
        "strict_or_final_test_artifacts_used_for_selection": False,
        "selection_evidence_partition": "P0_ONLY",
        "positive_path_stage09_12_executed": False,
        "scientific_changes_after_observation": False,
        "runtime_recovery_provenance": {
            "classification": "RUNTIME_ONLY_NON_SCIENTIFIC",
            "resume_migration": "manifests/STAGE4M_RESUME_PROVENANCE_MIGRATION.json",
            "rng_restore_compatibility": "manifests/STAGE4M_RNG_RESTORE_COMPATIBILITY_v1_0_3.json",
        },
        "checkpoint_payloads_deserialized": False,
        "training_or_evaluation_invoked": False,
        "source_artifact_count": len(input_files),
        "source_artifacts": input_files,
        "not_ready_marker": {
            "preserved_byte_for_byte": True,
            "bytes": len(marker_before),
            "sha256": sha256_bytes(marker_before),
        },
        "timestamp_policy": "NO_VOLATILE_TIMESTAMPS_IN_SCIENTIFIC_PAYLOAD",
    }


def render_report(audit: Mapping[str, Any]) -> bytes:
    lines = [
        "# Stage 4M v1.0.0 Final Negative Scientific Report",
        "",
        "## Immutable conclusion",
        "",
        f"`{NEGATIVE_DECISION}`",
        "",
        "All 12 frozen K0-K3/seed jobs completed their 40-epoch budgets. No arm met the frozen",
        "teacher-student agreement gate. No student is selected, promoted, canonical, or READY.",
        "K0 is recorded only as the **best observed failed arm**.",
        "",
        "## Recomputed P0 medians",
        "",
        "| Arm | Accuracy | Fixed-98 macro-F1 | Top-1 agreement | Teacher-student KL | Status |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for arm in ARMS:
        row = audit["arm_medians"][arm]
        lines.append(
            f"| {arm} | {row['accuracy']:.16g} | {row['f1']:.16g} | "
            f"{row['agreement']:.16g} | {row['kl']:.16g} | FAILED FROZEN GATE |"
        )
    lines.extend([
        "",
        "## Frozen architecture",
        "",
        f"- Teacher parameters: {EXPECTED_TEACHER_PARAMETERS}",
        f"- Deployed student parameters: {EXPECTED_STUDENT_PARAMETERS}",
        f"- Deployed/teacher ratio: {EXPECTED_PARAMETER_RATIO:.15f} (maximum {MAX_PARAMETER_RATIO:.2f})",
        "",
        "## Data-access and safety audit",
        "",
        f"- Drive training signal reads: {audit['io_counters']['training_signal_reads_drive']}",
        f"- Drive evaluation signal reads: {audit['io_counters']['evaluation_signal_reads_drive']}",
        f"- Authorized one-time Drive staging reads: {audit['io_counters']['staging_signal_reads_drive']}",
        "- All six strict counters: 0",
        "- Final test accessed: false",
        "- Strict/final-test evidence used for selection: false",
        "- Positive-path Stages 09-12 executed: false",
        "",
        "## Provenance and immutability",
        "",
        f"- Scientific configuration SHA-256: `{EXPECTED_CONFIGURATION_SHA256}`",
        f"- Teacher SHA-256: `{EXPECTED_TEACHER_SHA256}`",
        f"- Benchmark SHA-256: `{EXPECTED_BENCHMARK_SHA256}`",
        f"- Preserved NOT_READY SHA-256: `{audit['not_ready_marker']['sha256']}`",
        f"- Freeze inputs hashed: {audit['source_artifact_count']}",
        "- Checkpoint payloads deserialized: false",
        "- Training/evaluation invoked by this audit: false",
        "- Recovery hotfix history: runtime-only provenance; no scientific modification",
        "",
        "This report does not create `MANYTX_STAGE4M_READY`, does not promote K0, and does not",
        "authorize Stage 4.1M or any downstream scientific output.",
        "",
    ])
    return "\n".join(lines).encode("utf-8")


def render_marker(audit_sha: str, report_sha: str, manifest_sha: str) -> bytes:
    lines = [
        "MANYTX_STAGE4M_NEGATIVE_RESULT_FROZEN",
        "stage4m_version = 1.0.0",
        "training_complete = true",
        "arm_seed_jobs_complete = 12/12",
        "maximum_budget_epochs_completed = 480/480",
        f"scientific_result = {NEGATIVE_DECISION}",
        "canonical_student = NONE",
        "strict_access_violations = 0",
        "final_test_accessed = false",
        "scientific_changes_after_observation = false",
        "positive_path_stage09_12_executed = false",
        f"negative_audit_sha256 = {audit_sha}",
        f"negative_report_sha256 = {report_sha}",
        f"negative_freeze_manifest_sha256 = {manifest_sha}",
        "",
    ]
    return "\n".join(lines).encode("utf-8")


def atomic_write_exact(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.read_bytes() == data:
        return
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_freeze_outputs(root: Path, audit: Mapping[str, Any]) -> Dict[str, str]:
    not_ready_path = root / "MANYTX_STAGE4M_NOT_READY.txt"
    not_ready_before = not_ready_path.read_bytes()
    audit_bytes = canonical_json_bytes(audit)
    report_bytes = render_report(audit)
    audit_sha, report_sha = sha256_bytes(audit_bytes), sha256_bytes(report_bytes)
    manifest = {
        "manifest_marker": "STAGE4M_NEGATIVE_FREEZE_MANIFEST",
        "stage4m_version": STAGE4M_VERSION,
        "scientific_result": NEGATIVE_DECISION,
        "canonical_student": "NONE",
        "input_artifacts": audit["source_artifacts"],
        "output_artifacts": {
            "manifests/STAGE4M_FINAL_NEGATIVE_AUDIT.json": {"bytes": len(audit_bytes), "sha256": audit_sha},
            "reports/STAGE4M_FINAL_NEGATIVE_REPORT.md": {"bytes": len(report_bytes), "sha256": report_sha},
        },
        "declared_hash_exclusions": {
            "manifests/STAGE4M_NEGATIVE_FREEZE_MANIFEST.json": "self-referential",
            "MANYTX_STAGE4M_NEGATIVE_RESULT_FROZEN.txt": "contains freeze-manifest SHA-256",
        },
        "not_ready_marker_preserved_sha256": audit["not_ready_marker"]["sha256"],
        "scientific_payload_has_volatile_timestamp": False,
    }
    manifest_bytes = canonical_json_bytes(manifest)
    manifest_sha = sha256_bytes(manifest_bytes)
    marker_bytes = render_marker(audit_sha, report_sha, manifest_sha)
    payloads = {
        "reports/STAGE4M_FINAL_NEGATIVE_REPORT.md": report_bytes,
        "manifests/STAGE4M_FINAL_NEGATIVE_AUDIT.json": audit_bytes,
        "manifests/STAGE4M_NEGATIVE_FREEZE_MANIFEST.json": manifest_bytes,
        "MANYTX_STAGE4M_NEGATIVE_RESULT_FROZEN.txt": marker_bytes,
    }
    for relative, data in payloads.items():
        atomic_write_exact(root / relative, data)
    require(not_ready_path.read_bytes() == not_ready_before, "NOT_READY marker changed during freeze write")
    hashes = {relative: sha256_file(root / relative) for relative in payloads}
    require(hashes["manifests/STAGE4M_FINAL_NEGATIVE_AUDIT.json"] == audit_sha, "Written audit SHA mismatch")
    require(hashes["reports/STAGE4M_FINAL_NEGATIVE_REPORT.md"] == report_sha, "Written report SHA mismatch")
    require(hashes["manifests/STAGE4M_NEGATIVE_FREEZE_MANIFEST.json"] == manifest_sha, "Written manifest SHA mismatch")
    return hashes


def run(stage4m_root: Path, verify_only: bool = False) -> Dict[str, Any]:
    audit = audit_stage4m(stage4m_root)
    if verify_only:
        return {"audit": audit, "outputs": {}}
    outputs = write_freeze_outputs(stage4m_root, audit)
    return {"audit": audit, "outputs": outputs}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--branch-root", help="Canonical MANYTX_ZERO_DAY_BRANCH_v1.0.3 root")
    group.add_argument("--stage4m-root", help="Explicit 06_surrogate_kd root (primarily for validation)")
    parser.add_argument("--verify-only", action="store_true", help="Audit without writing freeze outputs")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        branch, output = locate_stage4m_root(args.branch_root, args.stage4m_root)
        print("=" * 100)
        print("STAGE 4M v1.0.0 — FINAL NEGATIVE SCIENTIFIC AUDIT / FREEZE")
        print("=" * 100)
        print(f"Branch root : {branch}")
        print(f"Stage4M root: {output}")
        print("Mode        : METADATA_ONLY / NO CHECKPOINT DESERIALIZATION / NO TRAINING")
        result = run(output, verify_only=args.verify_only)
        for arm in ARMS:
            values = result["audit"]["arm_medians"][arm]
            print(f"{arm}: accuracy={values['accuracy']:.12f} f1={values['f1']:.12f} "
                  f"agreement={values['agreement']:.12f} kl={values['kl']:.12f}")
        if args.verify_only:
            print("STAGE4M_FINAL_NEGATIVE_AUDIT_PASS")
        else:
            print("MANYTX_STAGE4M_NEGATIVE_RESULT_FROZEN")
            for relative, digest in result["outputs"].items():
                print(f"{relative}: {digest}")
        return 0
    except AuditAbort as exc:
        print("STAGE4M_FINAL_NEGATIVE_FREEZE_ABORT", file=sys.stderr)
        print(f"AuditAbort: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
