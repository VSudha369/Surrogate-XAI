#!/usr/bin/env python3
"""Colab launcher for Stage 4.1M v1.0.0 capacity recovery."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

CANONICAL_BRANCH = "MANYTX_ZERO_DAY_BRANCH_v1.0.3"
PIPELINE = "Stage4_1M_WiSig_ManyTx_Capacity_Recovery_v1_0_0.py"


def mount_or_verify_drive() -> None:
    my_drive = Path("/content/drive/MyDrive")
    if my_drive.is_dir():
        print("[PASS] Google Drive is already mounted and accessible")
        return
    try:
        from google.colab import drive  # type: ignore
        drive.mount("/content/drive", force_remount=False)
    except Exception as exc:
        raise RuntimeError("Mount Google Drive in the parent Colab cell before launching Stage 4.1M") from exc
    if not my_drive.is_dir():
        raise RuntimeError("Google Drive mount is not accessible")


def discover_root(explicit: str | None) -> Path:
    if explicit:
        root = Path(explicit).expanduser().resolve()
        if not root.is_dir():
            raise RuntimeError(f"Branch root does not exist: {root}")
        return root
    candidates = [path for path in Path("/content/drive/MyDrive").rglob(CANONICAL_BRANCH)
                  if (path / "01_benchmark_engineering").is_dir()
                  and (path / "06_surrogate_kd").is_dir()]
    if len(candidates) != 1:
        raise RuntimeError(f"Expected exactly one canonical branch root, found: {candidates}")
    return candidates[0].resolve()


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--repository-root", default=str(Path(__file__).resolve().parent))
    result.add_argument("--branch-root")
    mode = result.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--prepare-local-cache", action="store_true")
    mode.add_argument("--verify-local-cache", action="store_true")
    mode.add_argument("--resume", action="store_true")
    return result


def main() -> int:
    args = parser().parse_args()
    print("=" * 100)
    print("STAGE 4.1M — COLAB LAUNCHER v1.0.0")
    print("=" * 100)
    mount_or_verify_drive()
    repository = Path(args.repository_root).expanduser().resolve()
    pipeline = repository / PIPELINE
    if not pipeline.is_file():
        raise RuntimeError(f"Stage 4.1M pipeline not found: {pipeline}")
    root = discover_root(args.branch_root)
    print(f"Branch root    : {root}")
    print(f"Repository root: {repository}")
    print(f"Pipeline script: {pipeline}")
    try:
        import torch
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"GPU memory GiB: {torch.cuda.get_device_properties(0).total_memory / 2**30:.2f}")
        else:
            print("GPU: unavailable (preflight is allowed; canonical training requires CUDA)")
    except ImportError:
        print("GPU: PyTorch unavailable")
    command = [sys.executable, "-u", str(pipeline), "--branch-root", str(root),
               "--repository-root", str(repository)]
    if args.preflight: command.append("--preflight")
    elif args.prepare_local_cache: command.append("--prepare-local-cache")
    elif args.verify_local_cache: command.append("--verify-local-cache")
    else: command.append("--resume")
    environment = dict(os.environ); environment["PYTHONUNBUFFERED"] = "1"
    return subprocess.call(command, env=environment)


if __name__ == "__main__":
    raise SystemExit(main())
