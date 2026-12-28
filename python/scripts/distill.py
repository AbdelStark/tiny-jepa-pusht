#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jepa_pusht.data import load_hdf5_windows, synthetic_windows
from jepa_pusht.distill import distill_student, save_student
from jepa_pusht.student import StudentConfig, StudentWorldModel
from jepa_pusht.teacher import TeacherUnavailable, load_teacher


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--teacher-dir", default=None)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", required=True)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()

    if args.synthetic:
        windows = synthetic_windows(n=64, seed=0)
        teacher_latents = None
    else:
        if not args.dataset:
            raise SystemExit("--dataset is required unless --synthetic is set")
        windows = load_hdf5_windows(args.dataset)
        teacher_latents = None
        if args.teacher_dir:
            try:
                teacher = load_teacher(args.teacher_dir, device=args.device)
                teacher_latents = teacher.encode_numpy(windows["teacher_obs"])
            except TeacherUnavailable as exc:
                raise SystemExit(str(exc)) from exc

    student = StudentWorldModel(StudentConfig(latent_dim=args.latent_dim))
    history = distill_student(
        student,
        windows,
        teacher_latents,
        epochs=args.epochs,
        batch_size=args.batch_size,
        device=args.device if _has_device(args.device) else "cpu",
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_student(student, out)
    (out.with_suffix(".json")).write_text(json.dumps(history, indent=2) + "\n")
    print(json.dumps({"saved": str(out), "epochs": len(history)}))


def _has_device(device: str) -> bool:
    import torch

    if device.startswith("cuda"):
        return torch.cuda.is_available()
    return True


if __name__ == "__main__":
    main()
