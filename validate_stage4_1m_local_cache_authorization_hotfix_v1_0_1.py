#!/usr/bin/env python3
"""Regression validator for Stage 4.1M local-cache authorization hotfix v1.0.1."""
from __future__ import annotations

import ast
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

import numpy as np

import Stage4_1M_WiSig_ManyTx_Capacity_Recovery_v1_0_0 as m

ROOT = Path(__file__).resolve().parent
SOURCE_PATH = ROOT / "Stage4_1M_WiSig_ManyTx_Capacity_Recovery_v1_0_0.py"
STAGE4_PATH = ROOT / "Stage4M_WiSig_ManyTx_Surrogate_KD_v1_0_0.py"
SOURCE = SOURCE_PATH.read_text(encoding="utf-8")
TREE = ast.parse(SOURCE)
EXPECTED_STAGE4_SHA256 = "9f1889f2cd5efa2d38776f7524c52ce6989379c7717501ae9a9239949f8550d0"


def check(condition: bool, message: str = "regression assertion failed") -> None:
    if not condition:
        raise AssertionError(message)


def aborts(call: Callable[[], Any]) -> None:
    try:
        call()
    except m.ScientificAbort:
        return
    raise AssertionError("expected ScientificAbort")


class SpyNumpy:
    def __init__(self) -> None:
        self.opened: list[Path] = []

    def load(self, path: Path, **kwargs: Any) -> Any:
        self.opened.append(Path(path).resolve())
        return np.load(path, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(np, name)


def split_fixture(root: Path) -> tuple[Path, dict[str, int], SpyNumpy, m.StrictGuard]:
    branch = root / m.CANONICAL_BRANCH
    splits = branch / "01_benchmark_engineering" / "splits"; splits.mkdir(parents=True)
    counts = {name: 2 for name in m.AUTHORIZED_PARTITIONS}
    for offset, partition in enumerate(m.AUTHORIZED_PARTITIONS):
        np.save(splits / m.AUTHORIZED_INDEX_FILENAMES[partition], np.array([2 * offset, 2 * offset + 1], dtype=np.int64))
    np.save(splits / "calibration_unknown_indices.npy", np.array([20, 21], dtype=np.int64))
    np.save(splits / "strict_zero_day_test_indices.npy", np.array([22, 23], dtype=np.int64))
    np.save(splits / "final_test_indices.npy", np.array([24, 25], dtype=np.int64))
    spy = SpyNumpy(); output = branch / m.OUTPUT_DIRECTORY; output.mkdir()
    return branch, counts, spy, m.StrictGuard(branch, output, spy)


def run_protocol_validator() -> None:
    result = subprocess.run([sys.executable, str(ROOT / "validate_stage4_1m_capacity_recovery_v1_0_0.py")],
                            text=True, capture_output=True, check=False)
    check(result.returncode == 0 and "PASS (40/40)" in result.stdout, result.stdout + result.stderr)


def run_stage4_validator() -> None:
    result = subprocess.run([sys.executable, str(ROOT / "validate_stage4m_final_negative_freeze_v1_0_0.py")],
                            text=True, capture_output=True, check=False)
    check(result.returncode == 0 and "PASS (10/10)" in result.stdout, result.stdout + result.stderr)


def method_calls(method_name: str) -> set[str]:
    methods = [node for node in ast.walk(TREE) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
               and node.name == method_name]
    check(len(methods) == 1, f"expected one method named {method_name}")
    return {node.func.attr for node in ast.walk(methods[0])
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)}


def tests() -> list[tuple[str, Callable[[], None]]]:
    def authorized_context() -> None:
        with tempfile.TemporaryDirectory() as directory:
            branch, counts, spy, guard = split_fixture(Path(directory))
            result = m.resolve_authorized_partition_indices(branch, 30, guard, spy, counts)
            check(list(result) == list(m.AUTHORIZED_PARTITIONS))
            check({path.name for path in spy.opened} == set(m.AUTHORIZED_INDEX_FILENAMES.values()))

    def forbidden_never_opened() -> None:
        with tempfile.TemporaryDirectory() as directory:
            branch, counts, spy, guard = split_fixture(Path(directory))
            m.resolve_authorized_partition_indices(branch, 30, guard, spy, counts)
            opened = {path.name for path in spy.opened}
            check("calibration_unknown_indices.npy" not in opened)
            check("strict_zero_day_test_indices.npy" not in opened and "final_test_indices.npy" not in opened)

    def guard_rejects() -> None:
        with tempfile.TemporaryDirectory() as directory:
            branch, _, spy, guard = split_fixture(Path(directory)); splits = branch / "01_benchmark_engineering/splits"
            for filename in ("calibration_unknown_indices.npy", "strict_zero_day_test_indices.npy", "final_test_indices.npy"):
                aborts(lambda filename=filename: guard.forbid_data_path(splits / filename, "explicit forbidden request"))

    def manifest_exact() -> None:
        payload = {"allowed_partitions": list(m.AUTHORIZED_PARTITIONS),
                   "partitions": {name: {} for name in m.AUTHORIZED_PARTITIONS}}
        m.validate_authorized_cache_manifest(payload)
        aborts(lambda: m.validate_authorized_cache_manifest({**payload, "partitions": {**payload["partitions"], "calibration_unknown": {}}}))

    def no_forbidden_directory() -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in m.AUTHORIZED_PARTITIONS: (root / name).mkdir()
            m.assert_no_forbidden_cache_entries(root)
            (root / "calibration_unknown").mkdir()
            aborts(lambda: m.assert_no_forbidden_cache_entries(root))

    def legacy_failure_reproduced() -> None:
        with tempfile.TemporaryDirectory() as directory:
            branch, counts, spy, guard = split_fixture(Path(directory)); splits = branch / "01_benchmark_engineering/splits"
            def broad_legacy() -> None:
                for path in sorted(splits.glob("*.npy")):
                    guard.forbid_data_path(path, "partition index load"); spy.load(path, allow_pickle=False)
            aborts(broad_legacy)
            fresh = m.StrictGuard(branch, branch / m.OUTPUT_DIRECTORY, spy)
            result = m.resolve_authorized_partition_indices(branch, 30, fresh, spy, counts)
            check(set(result) == set(m.AUTHORIZED_PARTITIONS))

    return [
        ("01_exact_five_partition_context_resolves", authorized_context),
        ("02_calibration_unknown_never_opened", forbidden_never_opened),
        ("03_strict_and_final_indices_never_opened", forbidden_never_opened),
        ("04_guard_still_rejects_forbidden_requests", guard_rejects),
        ("05_inherited_broad_resolver_unreachable", lambda: check("self.stage26.resolve_benchmark" not in SOURCE and "resolve_authorized_stage4_1m_context" in SOURCE)),
        ("06_cache_manifest_exactly_five_partitions", manifest_exact),
        ("07_no_forbidden_cache_directory", no_forbidden_directory),
        ("08_frozen_stage4m_implementation_unchanged", lambda: check(m.sha256_file(STAGE4_PATH) == EXPECTED_STAGE4_SHA256)),
        ("09_partial_local_cache_is_verified_or_discarded", lambda: check("verify_local_data_cache(require_existing=False)" in STAGE4_PATH.read_text(encoding="utf-8") and "self.remove_disposable_local_cache()" in STAGE4_PATH.read_text(encoding="utf-8"))),
        ("10_old_canonical_failure_reproduced_and_fixed", legacy_failure_reproduced),
        ("11_original_stage4_1m_protocol_tests_pass", run_protocol_validator),
        ("12_stage4m_negative_freeze_tests_pass", run_stage4_validator),
        ("13_scientific_configuration_sha_unchanged", lambda: check(m.SCIENTIFIC_CONFIGURATION_SHA256 == "b7b9b15c7830b070185b61584bc64b646a49a9e44dfe2b3930d6c1f63ca58b5b")),
        ("14_preflight_never_resolves_signal_context", lambda: check("ensure_context" not in method_calls("preflight") and "resolve_benchmark" not in method_calls("preflight"))),
    ]


def main() -> int:
    compile(SOURCE, str(SOURCE_PATH), "exec")
    print("[PASS] hotfix executable compilation")
    passed = 0
    for name, test in tests():
        test(); passed += 1; print(f"[PASS] {name}")
    print(f"STAGE4_1M_LOCAL_CACHE_AUTHORIZATION_HOTFIX_VALIDATION_PASS ({passed}/14)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
