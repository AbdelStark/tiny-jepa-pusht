"""Run manifests: what produced an artifact, precisely enough to produce it again."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from jepa_pusht import data, teacher

REPO = Path(__file__).resolve().parents[2]
PACKAGES = ("torch", "numpy", "transformers", "stable-worldmodel", "pymunk", "pygame")


def git_state() -> dict:
    def run(*args: str) -> str:
        done = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True)
        return done.stdout.strip()

    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}


def installed(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def cpu_model() -> str:
    try:
        lines = Path("/proc/cpuinfo").read_text().splitlines()
        return next(x.split(":", 1)[1].strip() for x in lines if x.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor()


def manifest(**extra) -> dict:
    return {
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "git": git_state(),
        "python": platform.python_version(),
        "packages": {name: installed(name) for name in PACKAGES},
        "cpu": f"{cpu_model()} ({os.cpu_count()} vCPU)",
        "data": {"repo": data.REPO, "revision": data.REVISION},
        "teacher": {"repo": teacher.TEACHER_REPO, "revision": teacher.TEACHER_REVISION},
        **extra,
    }


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def write_json(path: str | Path, value: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(value, indent=2) + "\n")
    partial.rename(path)
