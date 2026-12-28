#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jepa_pusht.eval import evaluate_teacher_baseline
from jepa_pusht.teacher import download_teacher, expected_teacher_bytes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default="checkpoints/lewm-pusht")
    parser.add_argument("--out", default="artifacts/teacher_baseline.json")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    weights = Path(args.cache_dir) / "weights.pt"
    if args.download:
        weights = download_teacher(args.cache_dir)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    report = evaluate_teacher_baseline(str(weights) if weights.exists() else None, args.out)
    report["note"] = (
        "This command records checkpoint bytes and the published 96% baseline. "
        "It does not invent a measured success rate. Run the official "
        "stable-worldmodel eval from docs/GPU_RUNBOOK.md on a GPU machine."
    )
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if weights.exists() and weights.stat().st_size != expected_teacher_bytes():
        raise SystemExit("teacher weights.pt size does not match 72290721")


if __name__ == "__main__":
    main()
