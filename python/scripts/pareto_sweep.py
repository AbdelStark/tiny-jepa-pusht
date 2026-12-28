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
from jepa_pusht.export import export_student
from jepa_pusht.pareto import SWEEP, pareto_table
from jepa_pusht.qat import qat_finetune
from jepa_pusht.student import StudentConfig, StudentWorldModel
from jepa_pusht.teacher import TeacherUnavailable, load_teacher


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--teacher-dir", default=None)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--qat-epochs", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.synthetic:
        windows = synthetic_windows(64, seed=0)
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

    import torch

    device = args.device if (not args.device.startswith("cuda") or torch.cuda.is_available()) else "cpu"
    exported = []
    for spec in SWEEP:
        student = StudentWorldModel(
            StudentConfig(latent_dim=spec["latent_dim"], use_proposal=spec["proposal"])
        )
        distill_student(
            student,
            windows,
            teacher_latents,
            epochs=args.epochs,
            device=device,
        )
        qat_finetune(student, windows, bits=spec["bits"], epochs=args.qat_epochs, device=device)
        tag = f"z{spec['latent_dim']}_int{spec['bits']}_{'prop' if spec['proposal'] else 'noprop'}"
        ckpt = out_dir / f"{tag}.pt"
        jepa = out_dir / f"{tag}.jepa"
        save_student(student, ckpt)
        export_student(student, jepa, bits=spec["bits"], images=windows["obs"][:16])
        exported.append(str(jepa))
    report = pareto_table(exported, str(out_dir / "pareto.json"), episodes=2)
    print(json.dumps({"exported": exported, "rows": len(report["rows"])}))


if __name__ == "__main__":
    main()
