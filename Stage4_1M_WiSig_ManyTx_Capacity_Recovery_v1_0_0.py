#!/usr/bin/env python3
"""Stage 4.1M v1.0.0 — preregistered surrogate capacity/fidelity recovery.

This is a new experiment.  Stage 4M is a read-only negative predecessor.
Capacity (C1/C2/C3 width) is the only independent variable; the K1 objective,
teacher, data policy, gates, seeds, and two-phase compute policy are frozen.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import importlib.util
import json
import math
import os
import shutil
import statistics
import sys
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


PIPELINE_VERSION = "1.0.0"
LOCAL_CACHE_AUTHORIZATION_HOTFIX_VERSION = "1.0.1"
LOCAL_CACHE_AUTHORIZATION_HOTFIX_PARENT_COMMIT = "d30e53f580e246cc5d845d2155b085c8cfef0518"
EXPERIMENT = "STAGE4_1M_SURROGATE_CAPACITY_FIDELITY_RECOVERY"
OUTPUT_DIRECTORY = "06b_surrogate_capacity_recovery"
LOCAL_CACHE_DIRECTORY = "wisig_stage4_1m_local_v1_0_0"
CANONICAL_BRANCH = "MANYTX_ZERO_DAY_BRANCH_v1.0.3"
EXPECTED_TEACHER_SHA256 = "ed8698ca9ac6ba813e6d74734ac16987129b0e3079b865f9502974119414aaf4"
EXPECTED_BENCHMARK_SHA256 = "9cce10dcee47c81dad855da3bd5ff845af2b955cee1a0fe03084609560cbd3b9"
EXPECTED_STAGE4_CONFIGURATION_SHA256 = "78a6437a153f3a764fd3255bd6625bb350e24643611434deca60bbed9a566a80"
EXPECTED_STAGE4_NOT_READY_SHA256 = "c74bf4eeadc3ff368eec9e053fbf90f9b5f7b15735278d033816b923e7d31214"
EXPECTED_TEACHER_PARAMETERS = 849_634
EXPECTED_KNOWN_CLASSES = 98
SEEDS = (42, 123, 2026)
CANDIDATES = {"C1": 0.60, "C2": 0.70, "C3": 0.80}
AUTHORIZED_PARTITIONS = ("train_known", "p0", "p1", "p2", "p3")
PRELOCK_TEACHER_CACHE_PARTITIONS = ("train_known", "p0")
DIAGNOSTIC_PARTITIONS = ("p1", "p2", "p3")
EXPECTED_COUNTS = {"train_known": 388_139, "p0": 68_495, "p1": 153_529, "p2": 27_088, "p3": 8_992}
AUTHORIZED_INDEX_FILENAMES = {
    "train_known": "train_known_indices.npy",
    "p0": "validation_known_indices.npy",
    "p1": "cross_day_validation_indices.npy",
    "p2": "cross_receiver_validation_indices.npy",
    "p3": "cross_day_receiver_validation_indices.npy",
}
STRICT_COUNTER_KEYS = (
    "strict_signal_read_violations", "strict_label_read_violations",
    "strict_index_read_violations", "strict_score_read_violations",
    "strict_metric_read_violations", "strict_selection_violations",
)
STRICT_TOKENS = (
    "strict_zero_day", "strict_test", "strict_main", "strict_shift", "final_test",
    "final_zero_day", "calibration_unknown", "stage5", "xai",
)
STRICT_PATH_TOKENS = (
    "strict_zero_day", "strict_test", "strict_main", "strict_shift", "final_test",
    "final_zero_day", "calibration_unknown",
)
OBJECTIVE = {"ce": 0.5, "kd": 0.5, "repr": 0.0, "proto": 0.0}
KD_TEMPERATURE = 4.0
PHASE_A_EPOCHS = 15
PHASE_A_FUTILITY_THRESHOLD = 0.85
MAX_EPOCHS = 40
MIN_PHASE_B_EPOCH = 20
EARLY_STOPPING_PATIENCE = 8
AGREEMENT_TOLERANCE = 0.002
FINAL_AGREEMENT_GATE = 0.90
FINAL_ACCURACY_GATE = 0.8193773268
FINAL_F1_GATE = 0.8168258758
MAX_CAPACITY_RATIO = 0.67
NEGATIVE_DECISION = "SURROGATE_CAPACITY_RECOVERY_NOT_SUPPORTED_UNDER_FROZEN_STAGE4_1M_V1_0_0"

STAGE4_PREDECESSOR_FILES = (
    "MANYTX_STAGE4M_NEGATIVE_RESULT_FROZEN.txt",
    "MANYTX_STAGE4M_NOT_READY.txt",
    "reports/STAGE4M_FINAL_NEGATIVE_REPORT.md",
    "manifests/STAGE4M_FINAL_NEGATIVE_AUDIT.json",
    "manifests/STAGE4M_NEGATIVE_FREEZE_MANIFEST.json",
)


class ScientificAbort(RuntimeError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_bytes(payload: Any) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def sha256_object(payload: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def atomic_bytes(path: Path, data: bytes, root: Path) -> None:
    path, root = path.resolve(), root.resolve()
    if path != root and root not in path.parents:
        raise ScientificAbort(f"Write escaped Stage 4.1M root: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        handle.write(data); handle.flush(); os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_json(path: Path, payload: Any, root: Path) -> None:
    atomic_bytes(path, canonical_json_bytes(payload), root)


def atomic_text(path: Path, text: str, root: Path) -> None:
    atomic_bytes(path, text.encode("utf-8"), root)


def atomic_csv(path: Path, rows: Sequence[Mapping[str, Any]], root: Path) -> None:
    if not rows:
        atomic_text(path, "", root); return
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames: fieldnames.append(key)
    buffer = __import__("io").StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader(); writer.writerows(rows)
    atomic_text(path, buffer.getvalue(), root)


def require(condition: bool, message: str) -> None:
    if not condition: raise ScientificAbort(message)


def parse_freeze_marker(text: str) -> Dict[str, str]:
    lines = text.splitlines()
    require(bool(lines) and lines[0] == "MANYTX_STAGE4M_NEGATIVE_RESULT_FROZEN",
            "Stage 4M freeze marker mismatch")
    values: Dict[str, str] = {}
    for line in lines[1:]:
        if "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()
    return values


def audit_stage4_predecessor(stage4_root: Path) -> Dict[str, Any]:
    """Verify the frozen negative predecessor without deserializing checkpoints."""
    stage4_root = stage4_root.resolve()
    bound = [stage4_root / relative for relative in STAGE4_PREDECESSOR_FILES]
    require(all(path.is_file() for path in bound), "Frozen Stage 4M negative predecessor is incomplete")
    not_ready = stage4_root / "MANYTX_STAGE4M_NOT_READY.txt"
    report = stage4_root / "reports" / "STAGE4M_FINAL_NEGATIVE_REPORT.md"
    audit_path = stage4_root / "manifests" / "STAGE4M_FINAL_NEGATIVE_AUDIT.json"
    manifest_path = stage4_root / "manifests" / "STAGE4M_NEGATIVE_FREEZE_MANIFEST.json"
    marker_path = stage4_root / "MANYTX_STAGE4M_NEGATIVE_RESULT_FROZEN.txt"
    require(sha256_file(not_ready) == EXPECTED_STAGE4_NOT_READY_SHA256,
            "Preserved Stage 4M NOT_READY hash mismatch")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    marker = parse_freeze_marker(marker_path.read_text(encoding="utf-8"))
    require(audit.get("scientific_result") ==
            "SURROGATE_HYPOTHESIS_NOT_SUPPORTED_UNDER_FROZEN_STAGE4M_V1_0_0",
            "Stage 4M negative decision mismatch")
    require(audit.get("configuration_sha256") == EXPECTED_STAGE4_CONFIGURATION_SHA256,
            "Stage 4M configuration mismatch")
    require(audit.get("teacher_sha256") == EXPECTED_TEACHER_SHA256, "Stage 4M teacher mismatch")
    require(audit.get("benchmark_sha256") == EXPECTED_BENCHMARK_SHA256, "Stage 4M benchmark mismatch")
    require(audit.get("canonical_student") == "NONE" and audit.get("passing_arms") == [],
            "Stage 4M unexpectedly promoted a student")
    require(audit.get("strict_access_violations") == 0 and audit.get("final_test_accessed") is False,
            "Stage 4M predecessor safety status mismatch")
    actual = {
        "negative_audit_sha256": sha256_file(audit_path),
        "negative_report_sha256": sha256_file(report),
        "negative_freeze_manifest_sha256": sha256_file(manifest_path),
    }
    for key, digest in actual.items():
        require(marker.get(key) == digest, f"Stage 4M freeze marker hash mismatch: {key}")
    outputs = manifest.get("output_artifacts", {})
    for relative, key in (("manifests/STAGE4M_FINAL_NEGATIVE_AUDIT.json", "negative_audit_sha256"),
                          ("reports/STAGE4M_FINAL_NEGATIVE_REPORT.md", "negative_report_sha256")):
        require(outputs.get(relative, {}).get("sha256") == actual[key],
                f"Stage 4M freeze manifest hash mismatch: {relative}")
    require(manifest.get("not_ready_marker_preserved_sha256") == EXPECTED_STAGE4_NOT_READY_SHA256,
            "Stage 4M freeze manifest does not preserve NOT_READY")
    return {
        "status": "PASS", "stage4m_read_only": True,
        "configuration_sha256": EXPECTED_STAGE4_CONFIGURATION_SHA256,
        "teacher_sha256": EXPECTED_TEACHER_SHA256,
        "benchmark_sha256": EXPECTED_BENCHMARK_SHA256,
        "bound_files": [{"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}
                        for path in bound],
    }


def even_width(base: int, multiplier: float, minimum: int = 16) -> int:
    value = max(minimum, int(round(base * multiplier)))
    return value if value % 2 == 0 else value + 1


def channel_tuple(multiplier: float) -> Tuple[int, int, int, int]:
    return tuple(even_width(base, multiplier) for base in (32, 64, 128, 256))  # type: ignore[return-value]


def deployed_parameter_count(multiplier: float) -> int:
    a, b, c, d = channel_tuple(multiplier)
    count = 2 * a + 2 * a                         # IQ 1x1 + GroupNorm
    count += 7 * a * b + 2 * b                   # IQ mixer stride block
    count += 8 * b * b + 4 * b                   # residual b -> b
    count += 5 * b * c + 4 * c + 3 * c * c + b * c
    count += 8 * c * c + 4 * c                   # residual c -> c
    count += 5 * c * d + 4 * d + 3 * d * d + c * d
    count += 2 * d * d + d + 2 * d               # projection linear + LayerNorm
    count += 64 * d + 64                          # 64-D embedding
    count += 64 * 98 + 98                        # fixed 98-class head
    return count


def architecture_rows() -> List[Dict[str, Any]]:
    rows = []
    for candidate, multiplier in CANDIDATES.items():
        channels = channel_tuple(multiplier)
        parameters = deployed_parameter_count(multiplier)
        layer_table = {
            "iq_mixer": [2, channels[0], channels[1]],
            "temporal_blocks": [[channels[1], channels[1]], [channels[1], channels[2]],
                                [channels[2], channels[2]], [channels[2], channels[3]]],
            "projection": [2 * channels[3], channels[3], 64], "classifier": [64, 98],
        }
        rows.append({
            "candidate": candidate, "width_multiplier": multiplier, "channels": list(channels),
            "deployed_parameter_count": parameters, "training_only_auxiliary_parameter_count": 0,
            "teacher_parameter_count": EXPECTED_TEACHER_PARAMETERS,
            "deployed_to_teacher_ratio": parameters / EXPECTED_TEACHER_PARAMETERS,
            "compression_factor_teacher_over_student": EXPECTED_TEACHER_PARAMETERS / parameters,
            "layer_table": layer_table,
            "architecture_signature_sha256": sha256_object({"topology": "STAGE4M_WIDTH_ONLY", "layers": layer_table}),
        })
    return rows


def validate_architecture_preregistration(rows: Sequence[Mapping[str, Any]]) -> None:
    require([row.get("candidate") for row in rows] == list(CANDIDATES), "Capacity set/order must be exactly C1/C2/C3")
    require([float(row["width_multiplier"]) for row in rows] == list(CANDIDATES.values()), "Capacity widths changed")
    counts = [int(row["deployed_parameter_count"]) for row in rows]
    require(counts == sorted(counts) and len(set(counts)) == 3, "Capacity parameter counts are not strictly increasing")
    require(all(float(row["deployed_to_teacher_ratio"]) <= MAX_CAPACITY_RATIO for row in rows),
            "Preregistered capacity exceeds 0.67 before training")


def objective_policy() -> Dict[str, Any]:
    return {
        "objective_id": "STAGE4M_K1_ONLY", "weights": dict(OBJECTIVE), "temperature": KD_TEMPERATURE,
        "ce": "cross_entropy(student_logits,labels)",
        "kd": "T^2*KL(log_softmax(student_logits/T),softmax(teacher_logits/T))",
        "representation_loss": False, "prototype_loss": False,
        "alpha_search": False, "temperature_search": False, "objective_search": False,
    }


def phase_a_decision(seed_best_agreements: Sequence[float]) -> str:
    require(len(seed_best_agreements) == 3, "Phase A requires exactly three seed results")
    median = float(statistics.median(seed_best_agreements))
    return "PHASE_B_SURVIVOR" if median >= PHASE_A_FUTILITY_THRESHOLD else "FUTILE_AT_PHASE_A"


def phase_b_resume_allowed(completed_epoch: int, phase_a_decision_value: str, scheduler_last_epoch: int) -> bool:
    return (phase_a_decision_value == "PHASE_B_SURVIVOR" and completed_epoch == PHASE_A_EPOCHS
            and scheduler_last_epoch == PHASE_A_EPOCHS)


def strict_counters_zero(counters: Mapping[str, Any]) -> bool:
    return set(counters) == set(STRICT_COUNTER_KEYS) and all(counters[key] == 0 for key in STRICT_COUNTER_KEYS)


def terminal_marker_choice(selected_capacity: Optional[str]) -> str:
    return "MANYTX_STAGE4_1M_READY.txt" if selected_capacity is not None else "MANYTX_STAGE4_1M_NOT_READY.txt"


def resolve_authorized_partition_indices(
    branch_root: Path,
    total: int,
    guard: Any,
    np_module: Any,
    expected_counts: Mapping[str, int] = EXPECTED_COUNTS,
) -> Dict[str, Any]:
    """Open only the five explicitly authorized frozen split arrays."""
    require(set(expected_counts) == set(AUTHORIZED_PARTITIONS), "Authorized partition-count policy changed")
    engineering = branch_root.resolve() / "01_benchmark_engineering"
    partitions: Dict[str, Any] = {}
    for partition in AUTHORIZED_PARTITIONS:
        filename = AUTHORIZED_INDEX_FILENAMES[partition]
        path = (engineering / "splits" / filename).resolve()
        require(path.is_file(), f"Missing authorized frozen split: {path}")
        require(engineering.resolve() in path.parents, f"Authorized split escaped benchmark tree: {path}")
        guard.forbid_data_path(path, "authorized Stage 4.1M partition index load")
        values = np_module.asarray(np_module.load(path, allow_pickle=False), dtype=np_module.int64).reshape(-1)
        require(len(values) == int(expected_counts[partition]),
                f"{partition} count {len(values):,} != frozen count {expected_counts[partition]:,}")
        require(len(np_module.unique(values)) == len(values), f"Duplicate indices in {partition}")
        require(not len(values) or (int(values.min()) >= 0 and int(values.max()) < total),
                f"Out-of-range indices in {partition}")
        guard.register_allowed_indices(partition, values); partitions[partition] = values
    combined = np_module.concatenate([partitions[name] for name in AUTHORIZED_PARTITIONS])
    require(len(np_module.unique(combined)) == len(combined), "Authorized Stage 4.1M partitions overlap")
    return partitions


def resolve_authorized_stage4_1m_context(config: Any, guard: Any, stage26: Any) -> Any:
    """Resolve benchmark/schema metadata for the five Stage 4.1M partitions only."""
    canonical_h5_path = config.benchmark_path_resolved.resolve()
    require(canonical_h5_path.is_file(), f"Canonical benchmark missing: {canonical_h5_path}")
    require(sha256_file(canonical_h5_path) == EXPECTED_BENCHMARK_SHA256, "Canonical benchmark SHA mismatch")
    with stage26.h5py.File(canonical_h5_path, "r", swmr=True) as handle:
        schema_rows = stage26.h5_schema(handle)
        signal_key, orientation, total = stage26.choose_signal_dataset(handle, schema_rows)
        fields = {
            "transmitter": stage26.choose_metadata_field(handle, schema_rows, total,
                                                            ("transmitter_id", "tx_id", "transmitter", "tx")),
            "receiver": stage26.choose_metadata_field(handle, schema_rows, total,
                                                         ("receiver_id", "rx_id", "receiver", "rx")),
            "day": stage26.choose_metadata_field(handle, schema_rows, total,
                                                    ("day_id", "capture_date", "capture_day", "date", "day")),
            "equalized": stage26.choose_metadata_field(handle, schema_rows, total,
                                                          ("equalization_state", "equalized", "equalization", "eq_state")),
        }
        raw_indices = resolve_authorized_partition_indices(config.branch_root_path, total, guard, stage26.np)
        raw_meta: Dict[str, Dict[str, Any]] = {}
        for partition in AUTHORIZED_PARTITIONS:
            indices = raw_indices[partition]; guard.authorize_rows(partition, indices, "authorized metadata read")
            raw_meta[partition] = {}
            for name, field_ref in fields.items():
                values = stage26.read_h5_rows(handle[field_ref.dataset_path], indices, field_ref.compound_field)
                raw_meta[partition][name] = stage26.decode_string_array(values)
    train_tx = sorted({str(value) for value in raw_meta["train_known"]["transmitter"]}, key=stage26.natural_key)
    require(len(train_tx) == EXPECTED_KNOWN_CLASSES, "Train Known transmitter-class count mismatch")
    mapping = {transmitter: index for index, transmitter in enumerate(train_tx)}
    partitions: Dict[str, Any] = {}
    for name in AUTHORIZED_PARTITIONS:
        tx_raw = stage26.np.array([str(value) for value in raw_meta[name]["transmitter"]], dtype=object)
        absent = sorted(set(tx_raw) - set(mapping), key=stage26.natural_key)
        require(not absent, f"Known partition {name} has unknown transmitters: {absent}")
        partitions[name] = stage26.PartitionData(
            name=name, indices=stage26.np.asarray(raw_indices[name], dtype=stage26.np.int64),
            transmitter_raw=tx_raw,
            labels=stage26.np.array([mapping[str(value)] for value in tx_raw], dtype=stage26.np.int16),
            receiver=stage26.np.asarray(raw_meta[name]["receiver"], dtype=object),
            day=stage26.np.asarray(raw_meta[name]["day"], dtype=object),
            equalized=stage26.normalize_equalization(raw_meta[name]["equalized"]),
        )
    benchmark = stage26.ResolvedBenchmark(
        h5_path=canonical_h5_path, signal_key=signal_key, signal_orientation=orientation,
        total_samples=total, metadata_fields=fields, partitions=partitions,
        transmitter_mapping=mapping, schema_rows=schema_rows, canonical_h5_path=canonical_h5_path,
        runtime_backend="single_drive",
    )
    stage26.apply_partition_backend_policy(benchmark, "single_drive")
    require(set(benchmark.partitions) == set(AUTHORIZED_PARTITIONS), "Authorized context partition mismatch")
    return benchmark


def validate_authorized_cache_manifest(payload: Mapping[str, Any]) -> None:
    require(payload.get("allowed_partitions") == list(AUTHORIZED_PARTITIONS), "Authorized cache partition mismatch")
    require(set(payload.get("partitions", {})) == set(AUTHORIZED_PARTITIONS),
            "Forbidden or missing partition in Stage 4.1M cache")


def assert_no_forbidden_cache_entries(cache_root: Path) -> None:
    if not cache_root.exists():
        return
    forbidden = [path for path in cache_root.rglob("*")
                 if any(token in path.name.lower() for token in STRICT_PATH_TOKENS)]
    require(not forbidden, f"Forbidden Stage 4.1M local-cache entries: {forbidden}")


def p0_checkpoint_better(candidate: Mapping[str, float], incumbent: Optional[Mapping[str, float]]) -> bool:
    if incumbent is None: return True
    ca, ia = float(candidate["teacher_student_top1_agreement"]), float(incumbent["teacher_student_top1_agreement"])
    if ca > ia + AGREEMENT_TOLERANCE: return True
    if ia > ca + AGREEMENT_TOLERANCE: return False
    if float(candidate["teacher_student_kl"]) != float(incumbent["teacher_student_kl"]):
        return float(candidate["teacher_student_kl"]) < float(incumbent["teacher_student_kl"])
    if float(candidate["student_fixed98_macro_f1"]) != float(incumbent["student_fixed98_macro_f1"]):
        return float(candidate["student_fixed98_macro_f1"]) > float(incumbent["student_fixed98_macro_f1"])
    return int(candidate["epoch"]) < int(incumbent["epoch"])


def capacity_gate(summary: Mapping[str, Any]) -> bool:
    values = [summary.get(key) for key in ("median_agreement", "median_accuracy", "median_f1", "median_kl", "agreement_std")]
    require(all(isinstance(value, (int, float)) and math.isfinite(float(value)) for value in values), "Non-finite capacity summary")
    return (
        float(summary["median_agreement"]) >= FINAL_AGREEMENT_GATE
        and float(summary["median_accuracy"]) >= FINAL_ACCURACY_GATE
        and float(summary["median_f1"]) >= FINAL_F1_GATE
        and float(summary["deployed_to_teacher_ratio"]) <= MAX_CAPACITY_RATIO
        and summary.get("teacher_immutable") is True
        and summary.get("strict_counters_zero") is True
        and summary.get("final_test_untouched") is True
        and summary.get("all_seed_states_valid") is True
    )


def select_smallest_passing(summaries: Mapping[str, Mapping[str, Any]]) -> Optional[str]:
    passing = [candidate for candidate in CANDIDATES
               if summaries[candidate].get("passes") is not False and capacity_gate(summaries[candidate])]
    if not passing: return None
    return min(passing, key=lambda candidate: (
        float(summaries[candidate]["deployed_to_teacher_ratio"]),
        int(summaries[candidate]["deployed_parameter_count"]),
        -float(summaries[candidate]["median_agreement"]),
        float(summaries[candidate]["median_kl"]),
        float(summaries[candidate]["agreement_std"]),
        -float(summaries[candidate]["median_f1"]),
        CANDIDATES[candidate],
    ))


def scientific_payload() -> Dict[str, Any]:
    return {
        "experiment": EXPERIMENT, "version": PIPELINE_VERSION, "seeds": list(SEEDS),
        "candidates": CANDIDATES, "objective": objective_policy(), "training_partition": "train_known",
        "selection_partition": "p0", "post_selection_diagnostics": list(DIAGNOSTIC_PARTITIONS),
        "calibration_unknown_used": False, "strict_zero_day_access": "SEALED", "final_test_access": "SEALED",
        "optimizer": {"name": "AdamW", "lr": 0.001, "weight_decay": 0.0001},
        "scheduler": {"name": "CosineAnnealingLR", "T_max": 40, "eta_min": 0.00001, "restart_phase_b": False},
        "batch_size_train": 256, "batch_size_eval": 1024, "samples_per_tx": 4,
        "augmentation": "FROZEN_STAGE2_6M", "amp": True, "gradient_clip": 5.0,
        "workers": 2, "prefetch_factor": 2, "pin_memory": True, "persistent_workers": True,
        "phase_a": {"epochs": 15, "all_candidate_seed_jobs": 9, "maximum_budget": 135,
                    "futility_median_agreement": PHASE_A_FUTILITY_THRESHOLD},
        "phase_b": {"max_epoch": 40, "minimum_epoch": 20, "patience": 8,
                    "agreement_improvement_tolerance": AGREEMENT_TOLERANCE, "resume_epoch15_state": True},
        "final_gates": {"median_agreement": FINAL_AGREEMENT_GATE, "median_accuracy": FINAL_ACCURACY_GATE,
                        "median_fixed98_macro_f1": FINAL_F1_GATE, "maximum_parameter_ratio": MAX_CAPACITY_RATIO},
    }


def validate_scientific_payload(payload: Mapping[str, Any]) -> None:
    require(payload.get("candidates") == CANDIDATES, "Capacity candidates changed")
    objective = payload.get("objective", {})
    require(objective.get("objective_id") == "STAGE4M_K1_ONLY", "Objective must be K1 only")
    require(objective.get("weights") == OBJECTIVE, "K1 loss weights changed")
    require(objective.get("temperature") == KD_TEMPERATURE, "KD temperature changed")
    require(payload.get("training_partition") == "train_known", "Training partition changed")
    require(payload.get("selection_partition") == "p0", "Selection partition changed")
    require(payload.get("post_selection_diagnostics") == list(DIAGNOSTIC_PARTITIONS),
            "Post-lock diagnostic partition policy changed")
    require(payload.get("calibration_unknown_used") is False, "Calibration Unknown is forbidden")
    require(payload.get("strict_zero_day_access") == "SEALED" and payload.get("final_test_access") == "SEALED",
            "Strict/final-test policy changed")
    require(payload.get("phase_a") == {"epochs": 15, "all_candidate_seed_jobs": 9, "maximum_budget": 135,
                                        "futility_median_agreement": PHASE_A_FUTILITY_THRESHOLD},
            "Phase A compute/futility policy changed")
    require(payload.get("phase_b") == {"max_epoch": 40, "minimum_epoch": 20, "patience": 8,
                                        "agreement_improvement_tolerance": AGREEMENT_TOLERANCE,
                                        "resume_epoch15_state": True},
            "Phase B confirmation policy changed")
    require(payload.get("final_gates") == {"median_agreement": FINAL_AGREEMENT_GATE,
                                            "median_accuracy": FINAL_ACCURACY_GATE,
                                            "median_fixed98_macro_f1": FINAL_F1_GATE,
                                            "maximum_parameter_ratio": MAX_CAPACITY_RATIO},
            "Final capacity gates changed")


SCIENTIFIC_CONFIGURATION_SHA256 = sha256_object(scientific_payload())


@dataclass
class Stage41Config:
    branch_root: str
    repository_root: str
    output_dir: str = ""
    profile: str = "full"
    seeds: Tuple[int, ...] = SEEDS
    max_epochs: int = MAX_EPOCHS
    minimum_epochs: int = MIN_PHASE_B_EPOCH
    patience: int = EARLY_STOPPING_PATIENCE
    batch_size: int = 256
    eval_batch_size: int = 1024
    samples_per_tx: int = 4
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    gradient_clip_norm: float = 5.0
    amp_enabled: bool = True
    num_workers: int = 2
    prefetch_factor: int = 2
    pin_memory: bool = True
    persistent_workers: bool = True
    local_cache_root: str = "/content/wisig_stage4_1m_local_v1_0_0"
    resume: bool = True
    device: str = "auto"
    stage_start: int = 0
    stage_end: int = 14

    @property
    def branch_root_path(self) -> Path: return Path(self.branch_root).expanduser().resolve()
    @property
    def repository_root_path(self) -> Path: return Path(self.repository_root).expanduser().resolve()
    @property
    def output_root(self) -> Path:
        return Path(self.output_dir).expanduser().resolve() if self.output_dir else self.branch_root_path / OUTPUT_DIRECTORY

    def validate(self) -> None:
        require(self.branch_root_path.name == CANONICAL_BRANCH,
                f"Branch root must end in {CANONICAL_BRANCH}")
        require(tuple(self.seeds) == SEEDS, "Seeds must be exactly 42,123,2026")
        require(self.profile == "full", "Stage 4.1M canonical profile must be full")
        require(self.output_root.parent == self.branch_root_path and self.output_root.name == OUTPUT_DIRECTORY,
                "Stage 4.1M output must be canonical-root/06b_surrogate_capacity_recovery")
        require(0 <= self.stage_start <= self.stage_end <= 14, "Stage range must be within 0..14")
        require((self.max_epochs, self.minimum_epochs, self.patience) == (40, 20, 8), "Epoch/early-stop policy changed")
        require((self.batch_size, self.eval_batch_size, self.samples_per_tx) == (256, 1024, 4), "Batch policy changed")
        root = Path(self.local_cache_root).expanduser().resolve()
        require(root.name == LOCAL_CACHE_DIRECTORY and "drive" not in {part.lower() for part in root.parts},
                "Stage 4.1M local cache must be disposable local SSD")
        validate_architecture_preregistration(architecture_rows())
        validate_scientific_payload(scientific_payload())

    def scientific_payload(self) -> Dict[str, Any]: return scientific_payload()
    def configuration_sha256(self) -> str: return SCIENTIFIC_CONFIGURATION_SHA256
    def runtime_io_payload(self) -> Dict[str, Any]:
        return {
            "policy_version": PIPELINE_VERSION, "canonical_data_source": "GOOGLE_DRIVE",
            "runtime_training_source": "COLAB_LOCAL_SSD", "canonical_results_destination": "GOOGLE_DRIVE",
            "local_cache_root": str(Path(self.local_cache_root).resolve()),
            "allowed_partitions": list(AUTHORIZED_PARTITIONS), "forbidden_partitions": list(STRICT_TOKENS),
            "strict_cache_allowed": False, "calibration_unknown_allowed": False,
            "training_signal_reads_drive_after_activation": 0, "evaluation_signal_reads_drive_after_activation": 0,
            "checkpoint_frequency": "EVERY_COMPLETED_EPOCH", "heartbeat_every_batches": 25,
            "interrupted_epoch_policy": "REPLAY_FROM_LAST_COMPLETED_EPOCH",
        }


class StrictGuard:
    def __init__(self, branch_root: Path, output_root: Path, np_module: Any):
        self.branch_root, self.output_root, self.np = branch_root.resolve(), output_root.resolve(), np_module
        self._counters = {key: 0 for key in STRICT_COUNTER_KEYS}; self._allowed: Dict[str, Any] = {}

    @staticmethod
    def is_strict_path(path: Path) -> bool:
        token = path.as_posix().lower(); return any(item in token for item in STRICT_PATH_TOKENS)

    def reject(self, kind: str, detail: str) -> None:
        key = f"strict_{kind}_read_violations" if kind != "selection" else "strict_selection_violations"
        if key not in self._counters: key = "strict_metric_read_violations"
        self._counters[key] += 1
        raise ScientificAbort(f"STAGE4_1M_STRICT_ACCESS_VIOLATION[{kind}]: {detail}")

    def authorize_metadata(self, path: Path) -> None:
        if self.is_strict_path(path): self.reject("metric", str(path))
    def forbid_data_path(self, path: Path, operation: str) -> None:
        if self.is_strict_path(path): self.reject("signal", f"{operation}: {path}")
    def register_allowed_indices(self, partition: str, indices: Any) -> None:
        if partition not in AUTHORIZED_PARTITIONS: self.reject("index", partition)
        values = self.np.asarray(indices, dtype=self.np.int64)
        require(values.ndim == 1 and len(self.np.unique(values)) == len(values), f"Invalid indices: {partition}")
        self._allowed[partition] = values
    def authorize_rows(self, partition: str, indices: Any, operation: str) -> None:
        if partition not in self._allowed: self.reject("signal", f"unregistered {partition}")
        if not self.np.isin(self.np.asarray(indices, dtype=self.np.int64), self._allowed[partition]).all():
            self.reject("signal", f"unauthorized rows: {operation}")
    def counters(self) -> Dict[str, int]: return dict(self._counters)
    def assert_zero(self) -> None: require(not any(self._counters.values()), f"Strict counters nonzero: {self._counters}")
    def scan_output(self) -> None:
        if self.output_root.exists():
            for path in self.output_root.rglob("*"):
                if path.is_file() and self.is_strict_path(path): self.reject("metric", str(path))


def load_stage4_module(repository: Path) -> Any:
    path = repository / "Stage4M_WiSig_ManyTx_Surrogate_KD_v1_0_0.py"
    require(path.is_file(), f"Missing validated Stage 4M runtime utilities: {path}")
    spec = importlib.util.spec_from_file_location("stage4m_runtime_read_only", path)
    require(spec is not None and spec.loader is not None, "Cannot load Stage 4M runtime utilities")
    module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
    return module


def build_capacity_model(s4: Any, multiplier: float) -> Any:
    torch, nn, functional = s4.torch, s4.nn, s4.F
    def group_count(channels: int) -> int:
        value = min(8, channels)
        while channels % value:
            value -= 1
        return value

    class CapacitySurrogateNet(nn.Module):
        def __init__(self) -> None:
            super().__init__(); c1, c2, c3, c4 = channel_tuple(multiplier)
            self.iq_mixer = nn.Sequential(
                nn.Conv1d(2, c1, 1, bias=False), nn.GroupNorm(group_count(c1), c1), nn.SiLU(inplace=True),
                s4.ConvNormAct(c1, c2, 7, stride=2),
            )
            self.temporal = nn.Sequential(
                s4.ResidualTemporalBlock(c2, c2, dilation=1), s4.ResidualTemporalBlock(c2, c3, stride=2, dilation=1),
                s4.ResidualTemporalBlock(c3, c3, dilation=2), s4.ResidualTemporalBlock(c3, c4, stride=2, dilation=1),
            )
            self.projection = nn.Sequential(
                nn.Linear(2 * c4, c4), nn.LayerNorm(c4), nn.SiLU(inplace=True), nn.Dropout(0.1), nn.Linear(c4, 64),
            )
            self.classifier = nn.Linear(64, 98); self.embedding_dim, self.num_classes = 64, 98
        def forward(self, x: Any) -> Dict[str, Any]:
            features = self.temporal(self.iq_mixer(x))
            pooled = torch.cat((features.mean(-1), features.float().var(-1, unbiased=False).add(1e-8).sqrt().to(features.dtype)), 1)
            raw = self.projection(pooled)
            return {"logits": self.classifier(raw), "embedding_raw": raw,
                    "embedding_normalized": functional.normalize(raw.float(), dim=1, eps=1e-8)}
    return CapacitySurrogateNet()


def build_pipeline_class(s4: Any) -> Any:
    class Stage41Pipeline(s4.Stage4Pipeline):
        def _setup(self) -> None:
            for name in ("configs", "manifests", "checkpoints", "tables", "metrics", "reports", "figures",
                         "statistics", "logs", "teacher_cache_manifests"):
                (self.output / name).mkdir(parents=True, exist_ok=True)
            for candidate in CANDIDATES:
                for seed in SEEDS:
                    (self.output / "checkpoints" / candidate / f"seed_{seed}").mkdir(parents=True, exist_ok=True)
            self.logger = s4.logging.getLogger("stage4_1m")
            self.logger.handlers.clear(); self.logger.setLevel(s4.logging.INFO)
            formatter = s4.logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
            stream = s4.logging.StreamHandler(sys.stdout); stream.setFormatter(formatter); self.logger.addHandler(stream)
            file_handler = s4.logging.FileHandler(self.output / "logs" / "stage4_1m.log", encoding="utf-8")
            file_handler.setFormatter(formatter); self.logger.addHandler(file_handler)

        def __init__(self, config: Stage41Config):
            super().__init__(config)
            self.script_sha = sha256_file(Path(__file__).resolve())
            self.guard = StrictGuard(self.root, self.output, s4.np)
            self.runtime_io_policy_sha = sha256_object(config.runtime_io_payload())
            self.io_counters = {"training_signal_reads_local": 0, "training_signal_reads_drive": 0,
                                "evaluation_signal_reads_local": 0, "evaluation_signal_reads_drive": 0,
                                "staging_signal_reads_drive": 0}
            self.execution_context = {"stage": None, "phase": None, "candidate": None, "seed": None, "epoch": None}
            self.predecessor_lock_sha = None

        @property
        def local_cache_manifest_path(self) -> Path: return self.output / "manifests" / "STAGE4_1M_LOCAL_DATA_CACHE_MANIFEST.json"
        @property
        def local_cache_identity_path(self) -> Path: return self.output / "manifests" / "STAGE4_1M_LOCAL_DATA_IDENTITY.json"
        @property
        def local_io_policy_path(self) -> Path: return self.output / "manifests" / "STAGE4_1M_LOCAL_IO_POLICY.json"
        @property
        def live_progress_path(self) -> Path: return self.output / "manifests" / "STAGE4_1M_LIVE_PROGRESS.json"

        def _assert_local_cache_boundary(self) -> None:
            root = self.local_cache_root
            require(root.name == LOCAL_CACHE_DIRECTORY and "drive" not in {part.lower() for part in root.parts},
                    f"Unsafe Stage 4.1M local cache: {root}")

        def remove_disposable_local_cache(self) -> None:
            self._assert_local_cache_boundary(); root = self.local_cache_root
            if root.exists(): shutil.rmtree(root)
            self.local_cache_active = False

        def write_staging_status(self, state: str, **fields: Any) -> None:
            atomic_json(self.output / "manifests" / "STAGE4_1M_DATA_STAGING_STATUS.json",
                        {"state": state, "version": PIPELINE_VERSION, "strict_counters": self.guard.counters(),
                         "last_update": utc_now(), **fields}, self.output)

        def persist_io_counters(self) -> Path:
            path = self.output / "manifests" / "STAGE4_1M_IO_COUNTERS.json"
            atomic_json(path, {"status": "PASS" if not any(self.guard.counters().values()) else "FAIL",
                        "counters": self.io_counters, "strict_counters": self.guard.counters(),
                        "cache_active": self.local_cache_active, "updated_at": utc_now()}, self.output)
            return path

        def write_live_progress(self, event: str, **fields: Any) -> None:
            payload = {"experiment": EXPERIMENT, "version": PIPELINE_VERSION, "event": event,
                       **self.execution_context, "strict_counters": self.guard.counters(),
                       "io_counters": self.io_counters, "elapsed_seconds": time.perf_counter() - self.started_at,
                       "timestamp": utc_now(), **fields}
            atomic_json(self.live_progress_path, payload, self.output)

        def write_heartbeat(self, batch: int, total_batches: int, loss: float, ce: float, kd: float,
                            accounting: Mapping[str, int], amp_state: Mapping[str, int], optimizer: Any,
                            latest: Path) -> None:
            payload = {**self.execution_context, "batch": batch, "total_batches": total_batches,
                       "percent": 100.0 * batch / max(total_batches, 1),
                       "elapsed": time.perf_counter() - self.started_at, "loss": loss, "ce_loss": ce, "kd_loss": kd,
                       "optimizer_steps": accounting["optimizer_steps_completed"],
                       "AMP_overflows": amp_state["total_amp_overflows"],
                       "AMP_skipped_steps": accounting["amp_overflow_skipped_steps"],
                       "LR": optimizer.param_groups[0]["lr"],
                       "last_completed_epoch": int(self.execution_context["epoch"] or 1) - 1,
                       "latest_checkpoint": str(latest), "timestamp": utc_now()}
            atomic_json(self.output / "manifests" / "STAGE4_1M_HEARTBEAT.json", payload, self.output)

        def stage_checkpoint(self, stage: int) -> Path:
            return self.output / "manifests" / f"STAGE_{stage:02d}_CHECKPOINT.json"

        def complete_stage(self, stage: int, name: str, outputs: Sequence[Path], inputs: Sequence[Path] = ()) -> None:
            require(all(path.is_file() for path in outputs), f"Stage {stage:02d} missing output")
            require(all(path.is_file() for path in inputs), f"Stage {stage:02d} missing input")
            atomic_json(self.stage_checkpoint(stage), {
                "stage": stage, "stage_name": name, "status": "PASS", "version": PIPELINE_VERSION,
                "executable_sha256": self.script_sha, "configuration_sha256": SCIENTIFIC_CONFIGURATION_SHA256,
                "teacher_sha256": EXPECTED_TEACHER_SHA256, "benchmark_sha256": EXPECTED_BENCHMARK_SHA256,
                "inputs": [{"path": str(path), "sha256": sha256_file(path)} for path in inputs],
                "outputs": [{"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size} for path in outputs],
                "completed_at": utc_now(),
            }, self.output)

        def stage_current(self, stage: int) -> bool:
            path = self.stage_checkpoint(stage)
            if not path.is_file(): return False
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                if any((payload.get("stage") != stage, payload.get("status") != "PASS",
                        payload.get("executable_sha256") != self.script_sha,
                        payload.get("configuration_sha256") != SCIENTIFIC_CONFIGURATION_SHA256)): return False
                return all(Path(row["path"]).is_file() and sha256_file(Path(row["path"])) == row["sha256"]
                           for row in payload.get("outputs", []))
            except (OSError, KeyError, ValueError, json.JSONDecodeError): return False

        def _stage4_root(self) -> Path: return self.root / "06_surrogate_kd"

        def ensure_context(self) -> Any:
            if self.benchmark is None:
                compatibility = self.stage26.Stage26Config(
                    branch_root=str(self.root), device=str(self.device),
                    output_dir=str(self.root / "03_representation_ablation"),
                )
                self.benchmark = resolve_authorized_stage4_1m_context(compatibility, self.guard, self.stage26)
            require(set(self.benchmark.partitions) == set(AUTHORIZED_PARTITIONS),
                    "Stage 4.1M context contains a forbidden partition")
            return self.benchmark

        def stage_00(self) -> None:
            config_path = self.output / "configs" / "STAGE4_1M_SCIENTIFIC_CONFIG.json"
            policies = {
                "STAGE4_1M_DATA_POLICY.json": {"train": "train_known", "selection": "p0", "diagnostic_only": list(DIAGNOSTIC_PARTITIONS),
                                                 "calibration_unknown": "FORBIDDEN", "strict_and_final": "SEALED"},
                "STAGE4_1M_LOCAL_IO_POLICY.json": self.config.runtime_io_payload(),
                "STAGE4_1M_STRICT_GUARD_POLICY.json": {"counter_keys": list(STRICT_COUNTER_KEYS), "required": "ALL_ZERO"},
                "STAGE4_1M_PHASE_A_FUTILITY_POLICY.json": {"epochs": 15, "median_threshold": 0.85, "boundary_operator": ">="},
                "STAGE4_1M_SELECTION_POLICY.json": {"selection_partition": "p0", "smallest_passing_capacity": True,
                                                     "agreement_gate": .90, "accuracy_gate": FINAL_ACCURACY_GATE, "f1_gate": FINAL_F1_GATE},
                "STAGE4_1M_LOCAL_CACHE_AUTHORIZATION_HOTFIX_v1_0_1.json": {
                    "hotfix_version": LOCAL_CACHE_AUTHORIZATION_HOTFIX_VERSION,
                    "implementation_parent_commit": LOCAL_CACHE_AUTHORIZATION_HOTFIX_PARENT_COMMIT,
                    "failure_classification": "RUNTIME_DATA_ROUTING_ONLY", "scientific_change": False,
                    "scientific_configuration_sha256": SCIENTIFIC_CONFIGURATION_SHA256,
                    "authorized_partitions": list(AUTHORIZED_PARTITIONS),
                    "forbidden_partitions_opened": False,
                    "hotfix_executable_sha256": self.script_sha,
                },
            }
            atomic_json(config_path, {"configuration_sha256": SCIENTIFIC_CONFIGURATION_SHA256, "payload": scientific_payload()}, self.output)
            outputs = [config_path]
            for filename, payload in policies.items():
                path = self.output / "manifests" / filename; atomic_json(path, payload, self.output); outputs.append(path)
            self.complete_stage(0, "Experiment bootstrap/version lock", outputs)

        def stage_01(self) -> None:
            stage4 = self._stage4_root(); payload = audit_stage4_predecessor(stage4)
            bound = [stage4 / relative for relative in STAGE4_PREDECESSOR_FILES]
            path = self.output / "manifests" / "STAGE4_1M_PREDECESSOR_LOCK.json"
            atomic_json(path, payload, self.output); self.predecessor_lock_sha = sha256_file(path)
            self.complete_stage(1, "Stage 4M negative predecessor lock", [path], bound)

        def stage_02(self) -> None:
            require(sha256_file(self.teacher_path) == EXPECTED_TEACHER_SHA256, "Teacher file SHA mismatch")
            teacher = self.load_teacher(); before = s4.teacher_state_value_sha(teacher)
            with s4.torch.inference_mode():
                output = teacher(s4.torch.zeros(2, 2, 256, device=self.device))
            checks = {"parameter_count": s4.model_parameter_count(teacher) == EXPECTED_TEACHER_PARAMETERS,
                      "logits_shape": list(output["logits"].shape) == [2, 98],
                      "embedding_shape": list(output["embedding_normalized"].shape) == [2, 128],
                      "requires_grad_false": not any(parameter.requires_grad for parameter in teacher.parameters()),
                      "state_immutable": s4.teacher_state_value_sha(teacher) == before}
            require(all(checks.values()), f"Teacher equivalence failure: {checks}")
            path = self.output / "manifests" / "STAGE4_1M_TEACHER_EQUIVALENCE.json"
            atomic_json(path, {"status": "PASS", "checks": checks, "teacher_sha256": EXPECTED_TEACHER_SHA256,
                               "teacher_state_value_sha256": before}, self.output)
            self.complete_stage(2, "Teacher equivalence/immutability", [path], [self.teacher_path, self.stage_checkpoint(1)])

        def stage_03(self) -> None:
            rows = architecture_rows(); validate_architecture_preregistration(rows)
            for row in rows:
                model = build_capacity_model(s4, float(row["width_multiplier"]))
                require(s4.model_parameter_count(model) == row["deployed_parameter_count"],
                        f"Runtime/pure parameter count mismatch for {row['candidate']}")
                row["runtime_architecture_signature_sha256"] = s4.model_signature(model)
            path = self.output / "manifests" / "STAGE4_1M_CAPACITY_PREREGISTRATION.json"
            atomic_json(path, {"status": "PASS", "capacity_is_only_independent_variable": True,
                               "candidates": rows, "objective": objective_policy()}, self.output)
            self.complete_stage(3, "Capacity architecture preregistration", [path], [self.stage_checkpoint(2)])

        def stage_04(self) -> None:
            payload = self.ensure_local_data_cache()
            validate_authorized_cache_manifest(payload)
            assert_no_forbidden_cache_entries(self.local_cache_root)
            self.persist_io_counters()
            self.complete_stage(4, "Authorized local SSD cache", [self.local_cache_manifest_path, self.local_cache_identity_path,
                                self.local_io_policy_path], [self.stage_checkpoint(3)])

        def stage_05(self) -> None:
            outputs = []
            for partition in PRELOCK_TEACHER_CACHE_PARTITIONS:
                store = self.prepare_teacher_cache(partition)
                source = store / "store_manifest.json"; destination = self.output / "teacher_cache_manifests" / f"{partition}.json"
                atomic_json(destination, json.loads(source.read_text(encoding="utf-8")), self.output); outputs.append(destination)
            self.complete_stage(5, "Teacher-target cache/train-known preparation", outputs, [self.stage_checkpoint(4)])

        def candidate_row(self, candidate: str) -> Mapping[str, Any]:
            payload = json.loads((self.output / "manifests" / "STAGE4_1M_CAPACITY_PREREGISTRATION.json").read_text(encoding="utf-8"))
            return next(row for row in payload["candidates"] if row["candidate"] == candidate)

        def checkpoint_dir(self, candidate: str, seed: int) -> Path:
            return self.output / "checkpoints" / candidate / f"seed_{seed}"

        def restore_rng_safe(self, payload: Mapping[str, Any]) -> None:
            import random
            random.setstate(payload["python"]); s4.np.random.set_state(payload["numpy"])
            s4.torch.set_rng_state(payload["torch_cpu"].cpu())
            if s4.torch.cuda.is_available() and "torch_cuda" in payload:
                s4.torch.cuda.set_rng_state_all([state.cpu() for state in payload["torch_cuda"]])

        def checkpoint_fields(self, candidate: str, seed: int) -> Dict[str, Any]:
            row = self.candidate_row(candidate)
            return {"version": PIPELINE_VERSION, "configuration_sha256": SCIENTIFIC_CONFIGURATION_SHA256,
                    "teacher_sha256": EXPECTED_TEACHER_SHA256, "benchmark_sha256": EXPECTED_BENCHMARK_SHA256,
                    "cache_identity_sha256": sha256_file(self.local_cache_identity_path),
                    "runtime_policy_sha256": self.runtime_io_policy_sha, "candidate": candidate, "seed": seed,
                    "width_multiplier": row["width_multiplier"],
                    "architecture_signature": row["runtime_architecture_signature_sha256"],
                    "objective": OBJECTIVE, "temperature": KD_TEMPERATURE}

        def validate_checkpoint(self, payload: Mapping[str, Any], candidate: str, seed: int) -> None:
            expected = self.checkpoint_fields(candidate, seed)
            mismatches = [key for key, value in expected.items() if payload.get(key) != value]
            require(not mismatches, f"STALE_STAGE4_1M_CHECKPOINT {candidate}/seed={seed}: {mismatches}")

        def create_training_objects(self, candidate: str, seed: int) -> Tuple[Any, Any, Any, Any]:
            s4.seed_everything(seed); model = build_capacity_model(s4, CANDIDATES[candidate]).to(self.device)
            teacher_ids = {id(parameter) for parameter in self.load_teacher().parameters()}
            require(not any(id(parameter) in teacher_ids for parameter in model.parameters()), "Teacher entered optimizer")
            optimizer = s4.torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
            scheduler = s4.torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=40, eta_min=.00001)
            try: scaler = s4.torch.amp.GradScaler("cuda", enabled=self.device.type == "cuda")
            except (AttributeError, TypeError): scaler = s4.torch.cuda.amp.GradScaler(enabled=self.device.type == "cuda")
            return model, optimizer, scheduler, scaler

        def save_checkpoint(self, path: Path, candidate: str, seed: int, epoch: int, phase: str, model: Any,
                            optimizer: Any, scheduler: Any, scaler: Any, best: Mapping[str, Any], stale: int,
                            exposure_sha: str, amp_state: Mapping[str, int], accounting: Mapping[str, int]) -> None:
            payload = {**self.checkpoint_fields(candidate, seed), "completed_epoch": epoch, "phase": phase,
                       "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                       "scheduler_state": scheduler.state_dict(), "grad_scaler_state": scaler.state_dict(),
                       "best_epoch": int(best["epoch"]), "best_metrics": dict(best), "stale_epochs": stale,
                       "rng_state": s4.capture_rng(), "sampler_exposure_sha256": exposure_sha,
                       "amp_runtime_state": dict(amp_state), "epoch_amp_accounting": dict(accounting),
                       "teacher_in_optimizer": False, "teacher_immutable": True, "saved_at": utc_now()}
            s4.atomic_torch_save(path, payload, self.output)

        def train_candidate_seed(self, candidate: str, seed: int, target_epoch: int, phase: str) -> Dict[str, Any]:
            require(candidate in CANDIDATES and seed in SEEDS, "Unregistered candidate/seed")
            base = self.checkpoint_dir(candidate, seed); base.mkdir(parents=True, exist_ok=True)
            latest, best_path, history_path, status_path = base / "latest.pt", base / "best.pt", base / "history.csv", base / "epoch_status.json"
            self.execution_context.update({"phase": phase, "candidate": candidate, "seed": seed, "epoch": None})
            model, optimizer, scheduler, scaler = self.create_training_objects(candidate, seed)
            completed, best, stale = 0, None, 0; amp_state = s4.new_amp_runtime_state(); history: List[Dict[str, Any]] = []
            if self.config.resume and latest.is_file():
                payload = s4.safe_torch_load(latest, self.device); self.validate_checkpoint(payload, candidate, seed)
                model.load_state_dict(payload["model_state"], strict=True); optimizer.load_state_dict(payload["optimizer_state"])
                scheduler.load_state_dict(payload["scheduler_state"]); scaler.load_state_dict(payload["grad_scaler_state"])
                self.restore_rng_safe(payload["rng_state"]); completed = int(payload["completed_epoch"])
                best, stale = dict(payload["best_metrics"]), int(payload.get("stale_epochs", 0))
                loaded_amp = payload.get("amp_runtime_state", {}); amp_state.update({k: int(loaded_amp.get(k, v)) for k, v in amp_state.items()})
                if history_path.is_file(): history = [row for row in csv.DictReader(history_path.open(encoding="utf-8")) if int(row["epoch"]) <= completed]
            if phase == "PHASE_A": require(completed <= 15, "Phase A checkpoint exceeded epoch 15")
            if phase == "PHASE_B":
                require(candidate in self.survivors(), "Non-survivor entered Phase B")
                require(completed >= 15, "Phase B must resume completed epoch-15 state")
                require(int(scheduler.last_epoch) == completed, "Phase B scheduler state was reset or is stale")
            teacher_before = s4.teacher_state_value_sha(self.load_teacher())
            train_meta = self.ensure_context().partitions["train_known"]
            augmentation = self.stage26.RFAugmentation(self.compatibility_config())
            for epoch in range(completed + 1, target_epoch + 1):
                self.execution_context["epoch"] = epoch
                sampler = self.stage26.DomainBalancedTxSampler(train_meta.labels, train_meta.receiver, train_meta.day,
                    train_meta.equalized, 256, 4, seed, epoch)
                batches = list(iter(sampler)); exposure_sha = self.stage26.batch_exposure_sha256(batches)
                dataset, loader = self.build_loader("train_known", batches=batches, seed=seed * 1000 + epoch)
                require(getattr(dataset, "backend", None) == "sharded_local", "Training did not use local sharded cache")
                model.train(); generator = s4.torch.Generator(device=self.device.type); generator.manual_seed(seed * 1_000_003 + epoch)
                sums = {"total": 0.0, "ce": 0.0, "kd": 0.0}; samples = 0
                accounting = s4.new_epoch_amp_accounting(); parameters = list(model.parameters())
                last_loss = last_ce = last_kd = 0.0
                for batch_index, batch in enumerate(loader, 1):
                    self.io_counters["training_signal_reads_local"] += len(batch["x"])
                    x, labels = batch["x"].to(self.device, non_blocking=True), batch["y"].to(self.device, non_blocking=True)
                    optimizer.zero_grad(set_to_none=True); use_amp = self.device.type == "cuda"
                    student, teacher_out, augmented = s4.shared_augmented_training_forward(
                        "K1", x, augmentation, generator, model, self.load_teacher(), use_amp)
                    with s4.torch.autocast(device_type=self.device.type, dtype=s4.torch.float16, enabled=use_amp):
                        loss, parts = s4.compute_kd_losses("K1", student, teacher_out["logits"],
                            teacher_out["embedding_normalized"], labels, None, None)
                    require(bool(s4.torch.isfinite(loss)), f"Non-finite loss {candidate}/seed={seed}/epoch={epoch}")
                    scaler.scale(loss).backward(); scaler.unscale_(optimizer)
                    norm = s4.torch.nn.utils.clip_grad_norm_(parameters, 5.0)
                    updated = s4.apply_optimizer_step_with_amp_policy(optimizer, scaler, use_amp,
                        s4.gradients_finite(parameters, norm), amp_state, accounting,
                        f"{candidate}/seed={seed}/epoch={epoch}/batch={batch_index}", self.logger)
                    last_loss, last_ce, last_kd = float(loss.detach().cpu()), float(parts["ce"].detach().cpu()), float(parts["kd"].detach().cpu())
                    if updated:
                        count = len(augmented); samples += count; sums["total"] += last_loss * count
                        sums["ce"] += last_ce * count; sums["kd"] += last_kd * count
                    if batch_index % 25 == 0:
                        self.write_heartbeat(batch_index, len(loader), last_loss, last_ce, last_kd, accounting, amp_state, optimizer, latest)
                dataset.close(); s4.assert_epoch_has_optimizer_step(accounting, f"{candidate}/seed={seed}/epoch={epoch}")
                scheduler.step(); metrics = self.evaluate_student(model, "p0", None)
                metrics.update({"candidate": candidate, "seed": seed, "epoch": epoch})
                improved = p0_checkpoint_better(metrics, best); stale = 0 if improved else stale + 1
                if improved: best = dict(metrics)
                row = {**metrics, "train_total": sums["total"] / samples, "train_ce": sums["ce"] / samples,
                       "train_kd": sums["kd"] / samples, "exposure_sha256": exposure_sha, **accounting}
                history.append(row)
                self.save_checkpoint(latest, candidate, seed, epoch, phase, model, optimizer, scheduler, scaler,
                                     best, stale, exposure_sha, amp_state, accounting)
                if improved: s4.atomic_verified_copy(latest, best_path, self.output)
                atomic_csv(history_path, history, self.output)
                atomic_json(status_path, {"status": "EPOCH_COMPLETE", "candidate": candidate, "seed": seed, "phase": phase,
                    "completed_epoch": epoch, "best_epoch": int(best["epoch"]), "latest_sha256": sha256_file(latest),
                    "best_sha256": sha256_file(best_path), "history_sha256": sha256_file(history_path),
                    "scheduler_last_epoch": scheduler.last_epoch, "amp_runtime_state": amp_state,
                    "trusted_recovery_boundary": "LAST_COMPLETED_EPOCH"}, self.output)
                self.persist_io_counters()
                if phase == "PHASE_B" and epoch >= 20 and stale >= 8: break
            require(best_path.is_file(), f"Missing best checkpoint: {candidate}/seed={seed}")
            require(s4.teacher_state_value_sha(self.load_teacher()) == teacher_before and sha256_file(self.teacher_path) == EXPECTED_TEACHER_SHA256,
                    "Teacher mutated during capacity training")
            payload = s4.safe_torch_load(best_path, "cpu"); self.validate_checkpoint(payload, candidate, seed)
            return {**payload["best_metrics"], "candidate": candidate, "seed": seed,
                    "best_checkpoint_sha256": sha256_file(best_path), "teacher_immutable": True,
                    "completed_epoch": int(s4.safe_torch_load(latest, "cpu")["completed_epoch"])}

        def stage_06(self) -> None:
            self.execution_context["stage"] = 6; rows = []
            for candidate in CANDIDATES:
                for seed in SEEDS: rows.append(self.train_candidate_seed(candidate, seed, 15, "PHASE_A"))
            path = self.output / "tables" / "STAGE4_1M_PHASE_A_RESULTS.csv"; atomic_csv(path, rows, self.output)
            self.complete_stage(6, "Phase A all candidates/seeds through epoch 15", [path], [self.stage_checkpoint(5)])

        def stage_07(self) -> None:
            rows = list(csv.DictReader((self.output / "tables" / "STAGE4_1M_PHASE_A_RESULTS.csv").open(encoding="utf-8")))
            results = {}
            for candidate in CANDIDATES:
                subset = [row for row in rows if row["candidate"] == candidate]
                require({int(row["seed"]) for row in subset} == set(SEEDS), f"Incomplete Phase A: {candidate}")
                agreements = [float(row["teacher_student_top1_agreement"]) for row in subset]
                results[candidate] = {"seed_best_agreements": agreements, "median_best_P0_agreement_at_epoch15": statistics.median(agreements),
                                      "decision": phase_a_decision(agreements)}
            path = self.output / "manifests" / "STAGE4_1M_PHASE_A_FREEZE.json"
            atomic_json(path, {"status": "FROZEN", "threshold": .85, "results": results,
                               "phase_a_can_produce_ready": False}, self.output)
            self.complete_stage(7, "Phase A futility freeze", [path], [self.stage_checkpoint(6)])

        def survivors(self) -> List[str]:
            payload = json.loads((self.output / "manifests" / "STAGE4_1M_PHASE_A_FREEZE.json").read_text(encoding="utf-8"))
            return [candidate for candidate in CANDIDATES if payload["results"][candidate]["decision"] == "PHASE_B_SURVIVOR"]

        def stage_08(self) -> None:
            rows = []
            for candidate in self.survivors():
                for seed in SEEDS: rows.append(self.train_candidate_seed(candidate, seed, 40, "PHASE_B"))
            path = self.output / "tables" / "STAGE4_1M_PHASE_B_RESULTS.csv"; atomic_csv(path, rows, self.output)
            self.complete_stage(8, "Phase B survivor confirmation", [path], [self.stage_checkpoint(7)])

        def stage_09(self) -> None:
            rows: List[Dict[str, Any]] = []
            phase_b_path = self.output / "tables" / "STAGE4_1M_PHASE_B_RESULTS.csv"
            if phase_b_path.stat().st_size:
                rows = list(csv.DictReader(phase_b_path.open(encoding="utf-8")))
            summaries = {}
            prereg = {row["candidate"]: row for row in architecture_rows()}
            for candidate in CANDIDATES:
                subset = [row for row in rows if row.get("candidate") == candidate]
                if candidate not in self.survivors():
                    summaries[candidate] = {**prereg[candidate], "status": "FUTILE_AT_PHASE_A", "passes": False}; continue
                require({int(row["seed"]) for row in subset} == set(SEEDS), f"Invalid final seed set: {candidate}")
                agreements = [float(row["teacher_student_top1_agreement"]) for row in subset]
                summary = {**prereg[candidate], "median_agreement": statistics.median(agreements),
                           "agreement_std": statistics.stdev(agreements),
                           "median_kl": statistics.median(float(row["teacher_student_kl"]) for row in subset),
                           "median_accuracy": statistics.median(float(row["student_accuracy"]) for row in subset),
                           "median_f1": statistics.median(float(row["student_fixed98_macro_f1"]) for row in subset),
                           "teacher_immutable": all(str(row["teacher_immutable"]).lower() == "true" for row in subset),
                           "strict_counters_zero": not any(self.guard.counters().values()),
                           "final_test_untouched": True, "all_seed_states_valid": True}
                summary["passes"] = capacity_gate(summary); summary["status"] = "PASS" if summary["passes"] else "FAIL"
                summaries[candidate] = summary
            table = self.output / "tables" / "STAGE4_1M_P0_RESULTS.csv"
            atomic_csv(table, [{"candidate": candidate, **summary} for candidate, summary in summaries.items()], self.output)
            summary_path = self.output / "manifests" / "STAGE4_1M_P0_GATE_SUMMARY.json"
            atomic_json(summary_path, {"summaries": summaries, "gates": scientific_payload()["final_gates"]}, self.output)
            self.complete_stage(9, "P0 final gate evaluation", [table, summary_path], [self.stage_checkpoint(8)])

        def stage_10(self) -> None:
            summaries = json.loads((self.output / "manifests" / "STAGE4_1M_P0_GATE_SUMMARY.json").read_text(encoding="utf-8"))["summaries"]
            selected = select_smallest_passing(summaries)
            source = None
            if selected is not None:
                phase_rows = list(csv.DictReader((self.output / "tables" / "STAGE4_1M_PHASE_B_RESULTS.csv").open(encoding="utf-8")))
                candidate_rows = [row for row in phase_rows if row["candidate"] == selected]
                remaining = list(candidate_rows); best = max(float(row["teacher_student_top1_agreement"]) for row in remaining)
                remaining = [row for row in remaining if best - float(row["teacher_student_top1_agreement"]) <= .002]
                remaining.sort(key=lambda row: (float(row["teacher_student_kl"]), -float(row["student_fixed98_macro_f1"]), int(row["seed"])))
                chosen_seed = int(remaining[0]["seed"]); source = self.checkpoint_dir(selected, chosen_seed) / "best.pt"
            lock = self.output / "manifests" / "STAGE4_1M_CAPACITY_SELECTION_LOCK.json"
            atomic_json(lock, {"status": "LOCKED", "passing_candidates": [c for c in CANDIDATES if summaries[c].get("passes") is True],
                "selected_candidate": selected, "selected_checkpoint": str(source) if source else None,
                "selected_checkpoint_sha256": sha256_file(source) if source else None,
                "selection_partition": "p0", "p1_p3_can_change_selection": False,
                "calibration_unknown_used": False, "strict_used": False, "post_lock_model_changes": False}, self.output)
            self.complete_stage(10, "Capacity selection freeze", [lock], [self.stage_checkpoint(9)])

        def load_selected(self) -> Tuple[Optional[Any], Mapping[str, Any]]:
            lock = json.loads((self.output / "manifests" / "STAGE4_1M_CAPACITY_SELECTION_LOCK.json").read_text(encoding="utf-8"))
            candidate = lock.get("selected_candidate")
            if candidate is None: return None, lock
            payload = s4.safe_torch_load(Path(lock["selected_checkpoint"]), self.device)
            self.validate_checkpoint(payload, candidate, int(payload["seed"]))
            model = build_capacity_model(s4, CANDIDATES[candidate]).to(self.device)
            model.load_state_dict(payload["model_state"], strict=True); model.eval(); model.requires_grad_(False)
            return model, lock

        def stage_11(self) -> None:
            model, lock = self.load_selected(); rows = []
            if model is not None:
                lock_sha = sha256_file(self.output / "manifests" / "STAGE4_1M_CAPACITY_SELECTION_LOCK.json")
                for partition in DIAGNOSTIC_PARTITIONS:
                    metrics = self.evaluate_student(model, partition, None)
                    rows.append({"candidate": lock["selected_candidate"], "partition": partition, **metrics,
                                 "diagnostic_only": True, "selection_lock_sha256": lock_sha})
            path = self.output / "tables" / "STAGE4_1M_P1_P3_DIAGNOSTICS.csv"; atomic_csv(path, rows, self.output)
            self.complete_stage(11, "Post-lock P1-P3 diagnostics", [path], [self.stage_checkpoint(10)])

        def stage_12(self) -> None:
            lock = json.loads((self.output / "manifests" / "STAGE4_1M_CAPACITY_SELECTION_LOCK.json").read_text(encoding="utf-8"))
            path = self.output / "reports" / "STAGE4_1M_COMPRESSION_SUMMARY.json"
            atomic_json(path, {"teacher_parameters": EXPECTED_TEACHER_PARAMETERS, "candidates": architecture_rows(),
                               "selected_candidate": lock["selected_candidate"]}, self.output)
            self.complete_stage(12, "Compression/parameter summary", [path], [self.stage_checkpoint(11)])

        def stage_13(self) -> None:
            self.guard.assert_zero(); self.guard.scan_output()
            require(self.io_counters["training_signal_reads_drive"] == 0 and self.io_counters["evaluation_signal_reads_drive"] == 0,
                    "Drive signal read after local-cache activation")
            lock = json.loads((self.output / "manifests" / "STAGE4_1M_PREDECESSOR_LOCK.json").read_text(encoding="utf-8"))
            for row in lock["bound_files"]:
                path = Path(row["path"]); require(path.is_file() and sha256_file(path) == row["sha256"],
                                                  f"Frozen Stage 4M predecessor changed: {path}")
            audit = {"status": "PASS", "strict_counters": self.guard.counters(), "io_counters": self.io_counters,
                     "stage4m_tree_unchanged": True, "final_test_accessed": False, "calibration_unknown_accessed": False,
                     "teacher_immutable": sha256_file(self.teacher_path) == EXPECTED_TEACHER_SHA256,
                     "training_partition": "train_known", "selection_partition": "p0"}
            path = self.output / "manifests" / "STAGE4_1M_FINAL_AUDIT.json"; atomic_json(path, audit, self.output)
            self.complete_stage(13, "Final strict/I/O/provenance audit", [path, self.persist_io_counters()], [self.stage_checkpoint(12)])

        def stage_14(self) -> None:
            lock_path = self.output / "manifests" / "STAGE4_1M_CAPACITY_SELECTION_LOCK.json"
            lock = json.loads(lock_path.read_text(encoding="utf-8")); ready = self.output / "MANYTX_STAGE4_1M_READY.txt"
            not_ready = self.output / "MANYTX_STAGE4_1M_NOT_READY.txt"
            if lock["selected_candidate"] is None:
                if ready.exists(): ready.unlink()
                atomic_text(not_ready, f"MANYTX_STAGE4_1M_NOT_READY\ndecision = {NEGATIVE_DECISION}\ncanonical_student = NONE\n", self.output)
                marker = not_ready
            else:
                if not_ready.exists(): not_ready.unlink()
                atomic_text(ready, f"MANYTX_STAGE4_1M_READY\nselected_candidate = {lock['selected_candidate']}\n"
                            f"selection_lock_sha256 = {sha256_file(lock_path)}\nstrict_access_violations = 0\nfinal_test_accessed = false\n", self.output)
                marker = ready
            require(ready.exists() != not_ready.exists(), "READY/NOT_READY mutual exclusion failed")
            self.complete_stage(14, "Terminal READY or NOT_READY freeze", [marker], [self.stage_checkpoint(13), lock_path])

        def preflight(self) -> None:
            for stage in range(0, 4):
                if self.stage_current(stage): print(f"[REUSE] Stage {stage:02d} — hash-current")
                else: getattr(self, f"stage_{stage:02d}")(); print(f"[PASS] Stage {stage:02d}")
            payload = {"status": "STAGE4_1M_PREFLIGHT_PASS", "executable_sha256": self.script_sha,
                       "configuration_sha256": SCIENTIFIC_CONFIGURATION_SHA256, "training_performed": False,
                       "stage04_plus_executed": False, "ready_created": False, "strict_counters": self.guard.counters()}
            atomic_json(self.output / "manifests" / "STAGE4_1M_PREFLIGHT.json", payload, self.output)
            print("STAGE4_1M_PREFLIGHT_PASS")

        def prepare_local_cache_only(self) -> None:
            require(all(self.stage_current(stage) for stage in range(0, 4)), "Run current Stage 4.1M preflight first")
            self.stage_04(); print("STAGE4_1M_LOCAL_CACHE_READY")

        def run(self) -> None:
            stages = {stage: getattr(self, f"stage_{stage:02d}") for stage in range(15)}
            for stage in range(self.config.stage_start, self.config.stage_end + 1):
                self.execution_context["stage"] = stage
                if self.stage_current(stage):
                    if stage == 4:
                        require(self.verify_local_data_cache(True), "Hash-current Stage 04 local cache failed activation")
                    print(f"[REUSE] Stage {stage:02d} — hash-current"); continue
                stages[stage](); print(f"[PASS] Stage {stage:02d}")

    return Stage41Pipeline


def discover_branch_root(explicit: Optional[str]) -> Path:
    if explicit: return Path(explicit).expanduser().resolve()
    base = Path("/content/drive/MyDrive")
    candidates = [path for path in base.rglob(CANONICAL_BRANCH) if (path / "01_benchmark_engineering").is_dir()]
    require(len(candidates) == 1, f"Expected one canonical root, found {candidates}")
    return candidates[0].resolve()


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch-root"); parser.add_argument("--repository-root", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--output-dir"); parser.add_argument("--device", default="auto")
    parser.add_argument("--stage-start", type=int, default=0); parser.add_argument("--stage-end", type=int, default=14)
    parser.add_argument("--resume", action="store_true", help="Resume from hash-current stages/last completed epoch (default)")
    parser.add_argument("--no-resume", action="store_true")
    modes = parser.add_mutually_exclusive_group(); modes.add_argument("--preflight", action="store_true")
    modes.add_argument("--prepare-local-cache", action="store_true"); modes.add_argument("--verify-local-cache", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv); pipeline = None
    try:
        root = discover_branch_root(args.branch_root)
        config = Stage41Config(branch_root=str(root), repository_root=args.repository_root,
                               output_dir=args.output_dir or "", device=args.device,
                               stage_start=args.stage_start, stage_end=args.stage_end, resume=not args.no_resume)
        config.validate(); s4 = load_stage4_module(config.repository_root_path)
        pipeline = build_pipeline_class(s4)(config)
        print("=" * 100); print("STAGE 4.1M — SURROGATE CAPACITY / FIDELITY RECOVERY")
        print("TRAINING: DISABLED IN PREFLIGHT; STRICT/FINAL: SEALED; OBJECTIVE: K1 ONLY")
        print("=" * 100)
        if args.preflight: pipeline.preflight()
        elif args.prepare_local_cache: pipeline.prepare_local_cache_only()
        elif args.verify_local_cache:
            require(pipeline.verify_local_data_cache(True), "STAGE4_1M_LOCAL_CACHE_INVALID"); print("STAGE4_1M_LOCAL_CACHE_VERIFIED")
        else:
            require(pipeline.device.type == "cuda", "Canonical Stage 4.1M training requires CUDA")
            pipeline.run()
        return 0
    except KeyboardInterrupt:
        print("STAGE4_1M_INTERRUPTED_SAFE_TO_RESUME"); return 130
    except BaseException as exc:
        if pipeline is not None:
            atomic_json(pipeline.output / "manifests" / "STAGE4_1M_FAILURE.json",
                        {"status": "FAILED_NOT_TERMINAL", "error_type": type(exc).__name__, "error": str(exc),
                         "context": pipeline.execution_context, "strict_counters": pipeline.guard.counters(),
                         "traceback": traceback.format_exc(), "timestamp": utc_now()}, pipeline.output)
        print(f"STAGE4_1M_ABORT\n{type(exc).__name__}: {exc}"); traceback.print_exc(); return 1


if __name__ == "__main__": raise SystemExit(main())
