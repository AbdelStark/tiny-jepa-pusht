from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from jepa_pusht.eval import evaluate_integer_model, evaluate_teacher_baseline
from jepa_pusht.format import byte_accounting, load_jepa
from jepa_pusht.integer import IntegerPlanner
from jepa_pusht.pareto import pareto_table
from jepa_pusht.smoke import export_smoke
from jepa_pusht.spec import IMG_SIZE


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="jepa-pusht")
    sub = parser.add_subparsers(dest="cmd", required=True)

    smoke = sub.add_parser("export-smoke")
    smoke.add_argument("--out", required=True)
    smoke.add_argument("--bits", type=int, default=8)

    plan = sub.add_parser("plan")
    plan.add_argument("--model", required=True)
    plan.add_argument("--obs", required=True)
    plan.add_argument("--goal", required=True)
    plan.add_argument("--seed", type=int, default=None)
    plan.add_argument("--out", required=True)

    evaluate = sub.add_parser("eval-integer")
    evaluate.add_argument("--model", required=True)
    evaluate.add_argument("--episodes", type=int, default=4)
    evaluate.add_argument("--out", required=True)

    teacher = sub.add_parser("eval-teacher")
    teacher.add_argument("--weights", default=None)
    teacher.add_argument("--out", required=True)

    pareto = sub.add_parser("pareto")
    pareto.add_argument("--models", nargs="+", required=True)
    pareto.add_argument("--out", required=True)

    account = sub.add_parser("bytes")
    account.add_argument("--model", required=True)

    args = parser.parse_args(argv)
    if args.cmd == "export-smoke":
        blob = export_smoke(args.out, bits=args.bits)
        print(json.dumps({"path": args.out, "bytes": len(blob)}))
        return
    if args.cmd == "plan":
        model = load_jepa(args.model)
        obs = _read_image(args.obs, model.header.img_size)
        goal = _read_image(args.goal, model.header.img_size)
        result = IntegerPlanner(model).plan(obs, goal, seed=args.seed)
        Path(args.out).write_bytes(np.asarray(result.actions, dtype="<i2").tobytes())
        print(
            json.dumps(
                {
                    "plan_sha256": result.plan_sha256,
                    "best_cost": result.best_cost,
                    "actions": result.actions.reshape(-1).astype(int).tolist(),
                }
            )
        )
        return
    if args.cmd == "eval-integer":
        report = evaluate_integer_model(args.model, episodes=args.episodes)
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"wrote": args.out, "pending_official_eval": True}))
        return
    if args.cmd == "eval-teacher":
        report = evaluate_teacher_baseline(args.weights, args.out)
        print(json.dumps(report))
        return
    if args.cmd == "pareto":
        report = pareto_table(args.models, args.out)
        print(json.dumps({"wrote": args.out, "rows": len(report["rows"])}))
        return
    if args.cmd == "bytes":
        model = load_jepa(args.model)
        print(json.dumps(byte_accounting(model), indent=2))
        return
    raise SystemExit(f"unknown command {args.cmd}")


def _read_image(path: str, img_size: int) -> np.ndarray:
    raw = Path(path).read_bytes()
    expected = img_size * img_size * 3
    if len(raw) != expected:
        raise SystemExit(f"{path} must contain {expected} RGB bytes")
    return np.frombuffer(raw, dtype=np.uint8).reshape(img_size, img_size, 3)


if __name__ == "__main__":
    main()
