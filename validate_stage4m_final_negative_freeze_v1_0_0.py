#!/usr/bin/env python3
"""Regression validator for the Stage 4M v1.0.0 final negative freeze."""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import importlib.util
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Sequence


HERE = Path(__file__).resolve().parent
EXECUTABLE = HERE / "Stage4M_Final_Negative_Freeze_v1_0_0.py"


def load_module() -> Any:
    spec = importlib.util.spec_from_file_location("stage4m_negative_freeze", EXECUTABLE)
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load negative-freeze executable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


M = load_module()


CANONICAL_ROWS: Dict[str, List[Dict[str, float]]] = {
    "K0": [
        {"seed": 42, "accuracy": .8132272428644427, "f1": .8182467815757339, "agreement": .8333746790885925, "kl": .3294645845890045},
        {"seed": 123, "accuracy": .8241039491933718, "f1": .8305325273723835, "agreement": .8453463912010193, "kl": .290373295545578},
        {"seed": 2026, "accuracy": .8117380830717571, "f1": .8164114833045326, "agreement": .8322505354881287, "kl": .33252865076065063},
    ],
    "K1": [
        {"seed": 42, "accuracy": .8040148915979268, "f1": .8123590686352674, "agreement": .8163807392120361, "kl": .38562580943107605},
        {"seed": 123, "accuracy": .805358055332506, "f1": .8143912464638562, "agreement": .8202642798423767, "kl": .3774069547653198},
        {"seed": 2026, "accuracy": .797094678443682, "f1": .8075094272202659, "agreement": .8079568147659302, "kl": .41478365659713745},
    ],
    "K2": [
        {"seed": 42, "accuracy": .7955763194393751, "f1": .8044268485179151, "agreement": .8129936456680298, "kl": .41796281933784485},
        {"seed": 123, "accuracy": .8055478502080444, "f1": .8142442120095871, "agreement": .8232425451278687, "kl": .3779243230819702},
        {"seed": 2026, "accuracy": .8023067377180816, "f1": .8126072701459339, "agreement": .8170961141586304, "kl": .38749974966049194},
    ],
    "K3": [
        {"seed": 42, "accuracy": .7971968756843565, "f1": .8073221299859221, "agreement": .8135046362876892, "kl": .40783342719078064},
        {"seed": 123, "accuracy": .8011095700416089, "f1": .810453472352708, "agreement": .8115336894989014, "kl": .39973148703575134},
        {"seed": 2026, "accuracy": .7994306153733849, "f1": .8074764834369973, "agreement": .8155778050422668, "kl": .40633973479270935},
    ],
}


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bound(path: Path) -> Dict[str, Any]:
    return {"path": str(path), "sha256": sha(path), "bytes": path.stat().st_size}


def strict_zeroes() -> Dict[str, int]:
    return {key: 0 for key in M.STRICT_COUNTER_KEYS}


def create_fixture(parent: Path) -> Path:
    root = parent / M.STAGE4M_DIRECTORY
    (root / "manifests").mkdir(parents=True)
    (root / "tables").mkdir()
    (root / "reports").mkdir()
    (root / "performance").mkdir()
    (root / "publication").mkdir()
    (root / "checkpoints" / "canonical").mkdir(parents=True)
    (root / "MANYTX_STAGE4M_NOT_READY.txt").write_text(
        f"MANYTX_STAGE4M_NOT_READY\nScientificAbort: {M.NEGATIVE_DECISION}\n", encoding="utf-8"
    )
    write_json(root / "manifests" / "STAGE4M_FAILURE.json", {
        "stage": 8, "status": "MANYTX_STAGE4M_NOT_READY", "failure_class": "SCIENTIFIC_ABORT",
        "error_type": "ScientificAbort", "exception_type": "ScientificAbort",
        "error": M.NEGATIVE_DECISION, "message": M.NEGATIVE_DECISION,
        "strict_counters": strict_zeroes(),
    })
    write_json(root / "manifests" / "STAGE4M_IO_COUNTERS.json", {
        "status": "PASS", "pipeline_version": M.STAGE4M_VERSION,
        "counters": {"training_signal_reads_drive": 0, "evaluation_signal_reads_drive": 0,
                     "staging_signal_reads_drive": M.EXPECTED_STAGING_READS},
        "strict_counters": strict_zeroes(),
    })
    write_json(root / "manifests" / "STUDENT_ARCHITECTURE_FREEZE.json", {
        "status": "PASS", "teacher_parameter_count": M.EXPECTED_TEACHER_PARAMETERS,
        "deployed_parameter_count": M.EXPECTED_STUDENT_PARAMETERS,
        "deployed_to_teacher_ratio": M.EXPECTED_PARAMETER_RATIO,
    })
    write_json(root / "manifests" / "KD_OBJECTIVE_POLICY.json", {
        "version": M.STAGE4M_VERSION, "weight_search": False, "temperature_search": False,
        "arms": {arm: {} for arm in M.ARMS},
    })
    write_json(root / "manifests" / "TRAINING_TARGET_POLICY.json", {
        "version": M.STAGE4M_VERSION, "training_partition": "train_known", "teacher_targets_detached": True,
    })
    write_json(root / "manifests" / "STAGE4M_PREDECESSOR_LOCK.json", {
        "status": "PASS", "teacher_sha256": M.EXPECTED_TEACHER_SHA256,
        "benchmark_sha256": M.EXPECTED_BENCHMARK_SHA256,
    })
    write_json(root / "manifests" / "STAGE3M_STAGE4M_TEACHER_EQUIVALENCE.json", {
        "status": "PASS", "teacher_sha256": M.EXPECTED_TEACHER_SHA256,
        "partitions": [
            {"partition": partition, "row_count_equal": True, "global_indices_exact": True,
             "labels_exact": True, "predictions_exact": True}
            for partition in ("p0", "p1", "p2", "p3")
        ],
    })
    write_json(root / "manifests" / "STAGE4M_LOCAL_IO_POLICY.json", {
        "status": "PASS", "runtime_only": True,
        "ordinary_training_drive_signal_reads_allowed": False,
        "strict_cache_allowed": False,
        "forbidden_partitions": ["strict_zero_day_test", "strict_zero_day_shift_test", "final_zero_day"],
    })
    for name in (
        "STAGE4M_LOCAL_DATA_IDENTITY.json", "STAGE4M_RESUME_PROVENANCE_MIGRATION.json",
        "STAGE4M_RNG_RESTORE_COMPATIBILITY_v1_0_3.json",
    ):
        write_json(root / "manifests" / name, {"status": "PASS", "runtime_only": True})

    stage_outputs: Dict[int, List[Path]] = {
        1: [root / "manifests" / "STAGE4M_PREDECESSOR_LOCK.json"],
        3: [root / "manifests" / "STAGE4M_LOCAL_DATA_IDENTITY.json"],
    }
    headers = [
        "samples", "student_accuracy", "student_fixed98_macro_f1", "student_nll", "student_ece",
        "teacher_student_top1_agreement", "teacher_student_kl", "teacher_student_js", "partition",
        "projected_teacher_cosine", "arm", "seed", "epoch", "best_checkpoint_sha256",
        "teacher_immutable", "total_amp_overflows",
    ]
    for stage, arm in zip(range(4, 8), M.ARMS):
        table = root / "tables" / f"{arm}_P0_RESULTS.csv"
        result_rows = []
        outputs: List[Path] = []
        for observed in CANONICAL_ROWS[arm]:
            seed = int(observed["seed"])
            directory = root / "checkpoints" / arm / f"seed_{seed}"
            directory.mkdir(parents=True)
            latest = directory / "latest.pt"
            best = directory / "best.pt"
            latest.write_bytes(f"opaque latest {arm} {seed}\n".encode())
            best.write_bytes(f"opaque best {arm} {seed}\n".encode())
            history = directory / "history.csv"
            with history.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["epoch", "train_loss"])
                writer.writeheader()
                for epoch in range(1, M.EXPECTED_EPOCHS_PER_JOB + 1):
                    writer.writerow({"epoch": epoch, "train_loss": 1.0 / epoch})
            outputs.extend((latest, best, history))
            result_rows.append({
                "samples": 68495, "student_accuracy": observed["accuracy"],
                "student_fixed98_macro_f1": observed["f1"], "student_nll": .8, "student_ece": .03,
                "teacher_student_top1_agreement": observed["agreement"], "teacher_student_kl": observed["kl"],
                "teacher_student_js": .07, "partition": "p0", "projected_teacher_cosine": "",
                "arm": arm, "seed": seed, "epoch": 40, "best_checkpoint_sha256": sha(best),
                "teacher_immutable": True, "total_amp_overflows": 0,
            })
        with table.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=headers)
            writer.writeheader()
            writer.writerows(result_rows)
        stage_outputs[stage] = [table, *outputs]

    for stage in (1, 3, 4, 5, 6, 7):
        write_json(root / "manifests" / f"STAGE_{stage:02d}_CHECKPOINT.json", {
            "stage": stage, "stage_name": f"Synthetic Stage {stage:02d}", "status": "PASS",
            "pipeline_version": M.STAGE4M_VERSION,
            "configuration_sha256": M.EXPECTED_CONFIGURATION_SHA256,
            "teacher_sha256": M.EXPECTED_TEACHER_SHA256,
            "benchmark_sha256": M.EXPECTED_BENCHMARK_SHA256,
            "outputs": [bound(path) for path in stage_outputs[stage]],
        })
    return root


def expect_abort(root: Path, fragment: str | None = None) -> None:
    try:
        M.audit_stage4m(root)
    except M.AuditAbort as exc:
        if fragment is not None and fragment.lower() not in str(exc).lower():
            raise AssertionError(f"Abort did not contain {fragment!r}: {exc}") from exc
        return
    raise AssertionError("Expected AuditAbort")


def clone_fixture(source: Path, parent: Path, name: str) -> Path:
    destination = parent / name / M.STAGE4M_DIRECTORY
    destination.parent.mkdir(parents=True)
    shutil.copytree(source, destination)
    return destination


def test_success(base: Path) -> None:
    marker = base / "MANYTX_STAGE4M_NOT_READY.txt"
    original = marker.read_bytes()
    first = M.run(base)
    assert marker.read_bytes() == original
    assert first["audit"]["passing_arms"] == []
    assert first["audit"]["canonical_student"] == "NONE"
    assert first["audit"]["best_observed_failed_arm"] == "K0"
    assert (base / "MANYTX_STAGE4M_NEGATIVE_RESULT_FROZEN.txt").is_file()
    assert not (base / "MANYTX_STAGE4M_READY.txt").exists()


def test_idempotency_and_marker_preservation(base: Path) -> None:
    marker = base / "MANYTX_STAGE4M_NOT_READY.txt"
    original = marker.read_bytes()
    first = M.run(base)
    hashes_first = dict(first["outputs"])
    second = M.run(base)
    assert second["outputs"] == hashes_first
    assert marker.read_bytes() == original


def test_missing_seed(base: Path, work: Path) -> None:
    root = clone_fixture(base, work, "missing_seed")
    (root / "checkpoints" / "K2" / "seed_2026" / "latest.pt").unlink()
    expect_abort(root, "missing")


def test_altered_p0(base: Path, work: Path) -> None:
    root = clone_fixture(base, work, "altered_p0")
    path = root / "tables" / "K1_P0_RESULTS.csv"
    path.write_text(path.read_text(encoding="utf-8").replace("0.8040148915979268", "0.7040148915979268"), encoding="utf-8")
    expect_abort(root, "sha mismatch")


def test_altered_teacher_hash(base: Path, work: Path) -> None:
    root = clone_fixture(base, work, "teacher_hash")
    path = root / "manifests" / "STAGE4M_PREDECESSOR_LOCK.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["teacher_sha256"] = "0" * 64
    write_json(path, payload)
    stage = root / "manifests" / "STAGE_01_CHECKPOINT.json"
    checkpoint = json.loads(stage.read_text(encoding="utf-8"))
    checkpoint["outputs"] = [bound(path)]
    write_json(stage, checkpoint)
    expect_abort(root, "teacher sha")


def test_nonzero_strict_counter(base: Path, work: Path) -> None:
    root = clone_fixture(base, work, "strict_counter")
    path = root / "manifests" / "STAGE4M_IO_COUNTERS.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["strict_counters"][M.STRICT_COUNTER_KEYS[0]] = 1
    write_json(path, payload)
    expect_abort(root, "strict")


def test_canonical_student_rejected(base: Path, work: Path) -> None:
    root = clone_fixture(base, work, "canonical_student")
    (root / "checkpoints" / "canonical" / "canonical_surrogate_deploy.pt").write_bytes(b"forbidden")
    expect_abort(root, "canonical")


def rewrite_agreements_and_rebind(root: Path, arm: str, agreements: Sequence[float]) -> None:
    path = root / "tables" / f"{arm}_P0_RESULTS.csv"
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert len(rows) == len(agreements) == 3
    for row, agreement in zip(rows, agreements):
        row["teacher_student_top1_agreement"] = str(agreement)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    stage_number = 4 + M.ARMS.index(arm)
    stage = root / "manifests" / f"STAGE_{stage_number:02d}_CHECKPOINT.json"
    payload = json.loads(stage.read_text(encoding="utf-8"))
    for row in payload["outputs"]:
        if str(row["path"]).replace("\\", "/").endswith(f"tables/{arm}_P0_RESULTS.csv"):
            row.update(bound(path))
    write_json(stage, payload)


def test_arm_median_at_gate_rejected(base: Path, work: Path) -> None:
    root = clone_fixture(base, work, "median_agreement_gate")
    rewrite_agreements_and_rebind(root, "K3", [0.91, 0.90, 0.89])
    expect_abort(root, "median agreement")


def test_one_seed_above_gate_with_low_median_passes(base: Path, work: Path) -> None:
    root = clone_fixture(base, work, "one_seed_above_gate")
    canonical = CANONICAL_ROWS["K3"]
    # Preserve the exact frozen median while making one individual seed exceed 0.90.
    rewrite_agreements_and_rebind(
        root,
        "K3",
        [canonical[0]["agreement"], canonical[1]["agreement"], 0.91],
    )
    audit = M.audit_stage4m(root)
    assert audit["arm_medians"]["K3"]["agreement"] == M.EXPECTED_MEDIANS["K3"]["agreement"]


def test_no_training_or_stage41_path() -> None:
    source = EXECUTABLE.read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports = {
        alias.name.split(".")[0]
        for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    }
    assert not imports.intersection({"torch", "tensorflow", "jax", "numpy", "pandas", "subprocess"})
    assert "Stage4M_WiSig_ManyTx_Surrogate_KD" not in source
    assert "Stage4.1M" not in source and "Stage4_1M" not in source
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    call_names = {getattr(node.func, "id", "") for node in calls}
    assert not call_names.intersection({"train", "fit", "backward", "evaluate"})


def run_synthetic_matrix() -> List[str]:
    passed: List[str] = []
    with tempfile.TemporaryDirectory(prefix="stage4m-negative-freeze-") as temporary:
        work = Path(temporary)
        base = create_fixture(work / "canonical")
        tests: Sequence[tuple[str, Callable[[], None]]] = (
            ("current_canonical_stage4m_data_passes", lambda: test_success(base)),
            ("missing_seed_aborts", lambda: test_missing_seed(base, work)),
            ("altered_p0_result_aborts", lambda: test_altered_p0(base, work)),
            ("altered_teacher_hash_aborts", lambda: test_altered_teacher_hash(base, work)),
            ("nonzero_strict_counter_aborts", lambda: test_nonzero_strict_counter(base, work)),
            ("canonical_student_aborts", lambda: test_canonical_student_rejected(base, work)),
            ("arm_median_at_gate_aborts", lambda: test_arm_median_at_gate_rejected(base, work)),
            ("one_seed_above_gate_with_low_median_passes", lambda: test_one_seed_above_gate_with_low_median_passes(base, work)),
            ("idempotent_and_not_ready_preserved", lambda: test_idempotency_and_marker_preservation(base)),
            ("no_training_or_stage41_path", test_no_training_or_stage41_path),
        )
        for name, test in tests:
            test()
            passed.append(name)
            print(f"[PASS] {name}")
    return passed


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical-stage4m-root", help="Optionally run a read-only audit against real 06_surrogate_kd data")
    args = parser.parse_args(argv)
    compile(EXECUTABLE.read_text(encoding="utf-8"), str(EXECUTABLE), "exec")
    print("[PASS] executable compilation")
    passed = run_synthetic_matrix()
    if args.canonical_stage4m_root:
        result = M.run(Path(args.canonical_stage4m_root), verify_only=True)
        assert result["audit"]["audit_marker"] == "STAGE4M_FINAL_NEGATIVE_AUDIT_PASS"
        print("[PASS] canonical Drive metadata-only negative audit")
        passed.append("canonical_drive_metadata_only_negative_audit")
    print(f"STAGE4M_FINAL_NEGATIVE_FREEZE_VALIDATION_PASS ({len(passed)}/{len(passed)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
