#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jepa_pusht.data import load_hdf5_windows, synthetic_windows
from jepa_pusht.distill import load_student
from jepa_pusht.export import export_student
from jepa_pusht.qat import qat_finetune
from jepa_pusht.spec import EVAL_ELITES, EVAL_ITERS, EVAL_SAMPLES, EVAL_SEED, SMOKE_ELITES, SMOKE_ITERS, SMOKE_SAMPLES


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--student", required=True)
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--bits", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", required=True)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--demo-cem", action="store_true")
    args = parser.parse_args()

    student = load_student(args.student, device="cpu")
    windows = synthetic_windows(64, seed=1) if args.synthetic or not args.dataset else load_hdf5_windows(args.dataset)
    device = args.device
    import torch

    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    history = qat_finetune(
        student,
        windows,
        bits=args.bits,
        epochs=args.epochs,
        device=device,
    )
    cem = (
        (SMOKE_SAMPLES, SMOKE_ELITES, SMOKE_ITERS)
        if args.demo_cem
        else (EVAL_SAMPLES, EVAL_ELITES, EVAL_ITERS)
    )
    blob = export_student(
        student,
        args.out,
        bits=args.bits,
        images=windows["obs"][:16],
        cem_samples=cem[0],
        cem_elites=cem[1],
        cem_iters=cem[2],
        cem_seed=EVAL_SEED,
    )
    Path(args.out).with_suffix(".qat.json").write_text(json.dumps(history, indent=2) + "\n")
    print(json.dumps({"saved": args.out, "bytes": len(blob), "bits": args.bits}))


if __name__ == "__main__":
    main()
