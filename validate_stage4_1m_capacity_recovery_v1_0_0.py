#!/usr/bin/env python3
"""Forty-test static/synthetic validator for Stage 4.1M v1.0.0 (never trains)."""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict

import Stage4_1M_WiSig_ManyTx_Capacity_Recovery_v1_0_0 as m

SOURCE_PATH = Path(__file__).with_name("Stage4_1M_WiSig_ManyTx_Capacity_Recovery_v1_0_0.py")
LAUNCHER_PATH = Path(__file__).with_name("Stage4_1M_Colab_Launcher_v1_0_0.py")
SOURCE = SOURCE_PATH.read_text(encoding="utf-8")
TREE = ast.parse(SOURCE)


def check(condition: bool, message: str = "validation assertion failed") -> None:
    if not condition:
        raise AssertionError(message)


def aborts(call: Callable[[], Any]) -> None:
    try:
        call()
    except m.ScientificAbort:
        return
    raise AssertionError("expected ScientificAbort")


def fixture(root: Path, audit_updates: Dict[str, Any] | None = None) -> Path:
    (root / "reports").mkdir(parents=True)
    (root / "manifests").mkdir(parents=True)
    not_ready = (b"MANYTX_STAGE4M_NOT_READY\nScientificAbort: "
                 b"SURROGATE_HYPOTHESIS_NOT_SUPPORTED_UNDER_FROZEN_STAGE4M_V1_0_0\n")
    (root / "MANYTX_STAGE4M_NOT_READY.txt").write_bytes(not_ready)
    audit: Dict[str, Any] = {
        "scientific_result": "SURROGATE_HYPOTHESIS_NOT_SUPPORTED_UNDER_FROZEN_STAGE4M_V1_0_0",
        "configuration_sha256": m.EXPECTED_STAGE4_CONFIGURATION_SHA256,
        "teacher_sha256": m.EXPECTED_TEACHER_SHA256,
        "benchmark_sha256": m.EXPECTED_BENCHMARK_SHA256,
        "canonical_student": "NONE", "passing_arms": [], "strict_access_violations": 0,
        "final_test_accessed": False,
    }
    audit.update(audit_updates or {})
    audit_path = root / "manifests" / "STAGE4M_FINAL_NEGATIVE_AUDIT.json"
    report_path = root / "reports" / "STAGE4M_FINAL_NEGATIVE_REPORT.md"
    audit_path.write_bytes(m.canonical_json_bytes(audit)); report_path.write_text("# Frozen negative result\n", encoding="utf-8")
    outputs = {
        "manifests/STAGE4M_FINAL_NEGATIVE_AUDIT.json": {"sha256": m.sha256_file(audit_path)},
        "reports/STAGE4M_FINAL_NEGATIVE_REPORT.md": {"sha256": m.sha256_file(report_path)},
    }
    manifest = {"output_artifacts": outputs,
                "not_ready_marker_preserved_sha256": m.EXPECTED_STAGE4_NOT_READY_SHA256}
    manifest_path = root / "manifests" / "STAGE4M_NEGATIVE_FREEZE_MANIFEST.json"
    manifest_path.write_bytes(m.canonical_json_bytes(manifest))
    marker = "\n".join([
        "MANYTX_STAGE4M_NEGATIVE_RESULT_FROZEN",
        f"negative_audit_sha256 = {m.sha256_file(audit_path)}",
        f"negative_report_sha256 = {m.sha256_file(report_path)}",
        f"negative_freeze_manifest_sha256 = {m.sha256_file(manifest_path)}", "",
    ])
    (root / "MANYTX_STAGE4M_NEGATIVE_RESULT_FROZEN.txt").write_text(marker, encoding="utf-8")
    return root


def payload_mutation(path: tuple[str, ...], value: Any) -> Callable[[], None]:
    payload = copy.deepcopy(m.scientific_payload()); target: Dict[str, Any] = payload
    for key in path[:-1]: target = target[key]
    target[path[-1]] = value
    return lambda: m.validate_scientific_payload(payload)


def passing(candidate: str, ratio: float) -> Dict[str, Any]:
    return {"candidate": candidate, "deployed_parameter_count": 1, "deployed_to_teacher_ratio": ratio,
            "median_agreement": .91, "median_accuracy": .83, "median_f1": .82, "median_kl": .1,
            "agreement_std": .01, "teacher_immutable": True, "strict_counters_zero": True,
            "final_test_untouched": True, "all_seed_states_valid": True}


def tests() -> list[tuple[str, Callable[[], None]]]:
    rows = m.architecture_rows()
    test_list: list[tuple[str, Callable[[], None]]] = []

    def t1() -> None:
        with tempfile.TemporaryDirectory() as d: check(m.audit_stage4_predecessor(fixture(Path(d)))["status"] == "PASS")
    def t2() -> None:
        with tempfile.TemporaryDirectory() as d: aborts(lambda: m.audit_stage4_predecessor(Path(d)))
    def t3() -> None:
        with tempfile.TemporaryDirectory() as d:
            root = fixture(Path(d)); (root / "reports/STAGE4M_FINAL_NEGATIVE_REPORT.md").write_text("altered")
            aborts(lambda: m.audit_stage4_predecessor(root))
    def t4() -> None:
        with tempfile.TemporaryDirectory() as d: aborts(lambda: m.audit_stage4_predecessor(fixture(Path(d), {"teacher_sha256": "0" * 64})))
    def t5() -> None:
        with tempfile.TemporaryDirectory() as d: aborts(lambda: m.audit_stage4_predecessor(fixture(Path(d), {"benchmark_sha256": "0" * 64})))
    test_list.extend([
        ("01_frozen_stage4m_negative_predecessor_recognized", t1),
        ("02_missing_stage4m_freeze_aborts", t2),
        ("03_modified_stage4m_freeze_input_aborts", t3),
        ("04_teacher_hash_mismatch_aborts", t4),
        ("05_benchmark_hash_mismatch_aborts", t5),
        ("06_exact_widths_and_parameter_counts", lambda: check([(r["channels"], r["deployed_parameter_count"]) for r in rows] == [([20,38,78,154],310532),([22,46,90,180],417450),([26,52,102,206],537908)])),
        ("07_capacity_order_strictly_increasing", lambda: m.validate_architecture_preregistration(rows)),
        ("08_ratio_above_point67_aborts", lambda: aborts(lambda: m.validate_architecture_preregistration([{**r, "deployed_to_teacher_ratio": .68} if r["candidate"] == "C3" else r for r in rows]))),
        ("09_fourth_capacity_aborts", lambda: aborts(lambda: m.validate_architecture_preregistration([*rows, {**rows[-1], "candidate": "C4", "width_multiplier": .9}]))),
        ("10_non_k1_objective_aborts", lambda: aborts(payload_mutation(("objective","objective_id"), "K0"))),
        ("11_temperature_change_aborts", lambda: aborts(payload_mutation(("objective","temperature"), 3.0))),
        ("12_alpha_change_aborts", lambda: aborts(payload_mutation(("objective","weights"), {"ce":.4,"kd":.6,"repr":0.,"proto":0.}))),
        ("13_unknown_training_partition_aborts", lambda: aborts(payload_mutation(("training_partition",), "calibration_unknown"))),
        ("14_strict_training_partition_aborts", lambda: aborts(payload_mutation(("training_partition",), "strict_zero_day"))),
        ("15_p1_selection_aborts", lambda: aborts(payload_mutation(("selection_partition",), "p1"))),
        ("16_calibration_usage_aborts", lambda: aborts(payload_mutation(("calibration_unknown_used",), True))),
        ("17_final_test_access_aborts", lambda: aborts(payload_mutation(("final_test_access",), "OPEN"))),
        ("18_phase_a_exact_15_epochs", lambda: aborts(payload_mutation(("phase_a","epochs"), 14))),
        ("19_phase_a_boundary_0_85_survives", lambda: check(m.phase_a_decision([.84,.85,.90]) == "PHASE_B_SURVIVOR")),
        ("20_phase_a_below_boundary_futile", lambda: check(m.phase_a_decision([.80,.849999,.99]) == "FUTILE_AT_PHASE_A")),
        ("21_scheduler_state_not_reset", lambda: check(m.phase_b_resume_allowed(15,"PHASE_B_SURVIVOR",15) and not m.phase_b_resume_allowed(15,"PHASE_B_SURVIVOR",0))),
        ("22_phase_b_requires_epoch15_state", lambda: check(not m.phase_b_resume_allowed(14,"PHASE_B_SURVIVOR",14))),
        ("23_non_survivor_cannot_enter_phase_b", lambda: check(not m.phase_b_resume_allowed(15,"FUTILE_AT_PHASE_A",15))),
    ])
    base = passing("C1", rows[0]["deployed_to_teacher_ratio"])
    test_list.extend([
        ("24_agreement_gate_exact", lambda: check(m.capacity_gate({**base,"median_agreement":.90}) and not m.capacity_gate({**base,"median_agreement":.899999}))),
        ("25_accuracy_gate_exact", lambda: check(m.capacity_gate({**base,"median_accuracy":m.FINAL_ACCURACY_GATE}) and not m.capacity_gate({**base,"median_accuracy":m.FINAL_ACCURACY_GATE-1e-10}))),
        ("26_f1_gate_exact", lambda: check(m.capacity_gate({**base,"median_f1":m.FINAL_F1_GATE}) and not m.capacity_gate({**base,"median_f1":m.FINAL_F1_GATE-1e-10}))),
        ("27_smallest_passing_capacity_selected", lambda: check(m.select_smallest_passing({"C1":{"passes":False,"status":"FUTILE_AT_PHASE_A"},"C2":passing("C2",.49),"C3":passing("C3",.63)}) == "C2")),
        ("28_p1_p3_cannot_change_selection", lambda: check(m.PRELOCK_TEACHER_CACHE_PARTITIONS == ("train_known","p0") and m.scientific_payload()["post_selection_diagnostics"] == ["p1","p2","p3"] and '"p1_p3_can_change_selection": False' in SOURCE)),
        ("29_all_six_strict_counters_zero", lambda: check(m.strict_counters_zero({key:0 for key in m.STRICT_COUNTER_KEYS}) and not m.strict_counters_zero({**{key:0 for key in m.STRICT_COUNTER_KEYS},m.STRICT_COUNTER_KEYS[0]:1}) and not m.StrictGuard.is_strict_path(Path("/content/Surrogate-XAI/project_root/train_known.npy")))),
        ("30_teacher_immutable_and_not_optimized", lambda: check('teacher_in_optimizer": False' in SOURCE and 'requires_grad_(False)' in SOURCE)),
        ("31_drive_reads_zero_after_activation", lambda: check('training_signal_reads_drive"] == 0' in SOURCE and 'evaluation_signal_reads_drive"] == 0' in SOURCE)),
    ])
    def t32() -> None:
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/"06b_surrogate_capacity_recovery"; root.mkdir()
            aborts(lambda: m.atomic_text(Path(d)/"06_surrogate_kd"/"bad.txt","bad",root))
    test_list.extend([
        ("32_stage4m_output_tree_write_forbidden", t32),
        ("33_terminal_markers_mutually_exclusive", lambda: check(m.terminal_marker_choice(None).endswith("NOT_READY.txt") and m.terminal_marker_choice("C1").endswith("READY.txt"))),
        ("34_idempotent_manifest_generation", lambda: check(m.canonical_json_bytes(m.scientific_payload()) == m.canonical_json_bytes(m.scientific_payload()) and m.sha256_object(m.scientific_payload()) == m.SCIENTIFIC_CONFIGURATION_SHA256)),
        ("35_interrupted_epoch_replays_last_completed", lambda: check('trusted_recovery_boundary": "LAST_COMPLETED_EPOCH"' in SOURCE and 'range(completed + 1, target_epoch + 1)' in SOURCE)),
        ("36_amp_gradient_policy_preserved", lambda: check("apply_optimizer_step_with_amp_policy" in SOURCE and "assert_epoch_has_optimizer_step" in SOURCE)),
        ("37_rng_restore_cpu_cuda_safe", lambda: check('payload["torch_cpu"].cpu()' in SOURCE and 'state.cpu() for state in payload["torch_cuda"]' in SOURCE)),
        ("38_no_architecture_or_hyperparameter_search", lambda: check(m.objective_policy()["objective_search"] is False and list(m.CANDIDATES)==["C1","C2","C3"])),
        ("39_only_k1_training_calls", lambda: check(all(not isinstance(n,ast.Call) or not isinstance(n.func,ast.Attribute) or n.func.attr not in {"compute_kd_losses","shared_augmented_training_forward"} or (n.args and isinstance(n.args[0],ast.Constant) and n.args[0].value=="K1") for n in ast.walk(TREE)))),
        ("40_no_stage5_xai_or_downstream_invocation", lambda: check(not any(isinstance(n,(ast.Import,ast.ImportFrom)) and any("stage5" in a.name.lower() or "xai" in a.name.lower() for a in n.names) for n in ast.walk(TREE)) and "range(15)" in SOURCE)),
    ])
    check(len(test_list) == 40, f"expected 40 tests, got {len(test_list)}")
    return test_list


def main() -> int:
    compile(SOURCE, str(SOURCE_PATH), "exec"); compile(LAUNCHER_PATH.read_text(encoding="utf-8"), str(LAUNCHER_PATH), "exec")
    print("[PASS] executable and launcher compilation")
    passed = 0
    for name, test in tests():
        test(); passed += 1; print(f"[PASS] {name}")
    print(f"STAGE4_1M_CAPACITY_RECOVERY_VALIDATION_PASS ({passed}/40)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
