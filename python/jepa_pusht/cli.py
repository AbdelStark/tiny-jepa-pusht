"""Pipeline entry point: data -> label -> train -> export -> eval -> report.

Every stage is resumable or idempotent and reads its inputs from disk. Large artifacts live
under the work directory; models, results and manifests that are small enough to review are
committed to the repository.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from jepa_pusht.data import GOAL_OFFSET
from jepa_pusht.format import CemConfig, load
from jepa_pusht.provenance import REPO, manifest, sha256_bytes, write_json

MODELS, RESULTS, CONFIGS = REPO / "models", REPO / "results", REPO / "python" / "configs"

# Task sets. The CEM budget is chosen on `dev`; `official` and `test` are only reported.
TASKS = {
    "official": lambda data, n: data.official_episodes(n or 50),
    "dev": lambda data, n: data.split_episodes("dev", n or 200),
    "test": lambda data, n: data.split_episodes("test", n or 500),
}


def _data(args):
    from jepa_pusht.data import ExpertData

    return ExpertData(args.work / "expert")


def cmd_data(args) -> None:
    from jepa_pusht.data import download
    from jepa_pusht.teacher import download_teacher

    download(args.work / "expert")
    download_teacher(args.work / "teacher")
    print(f"expert data and teacher verified in {args.work}")


def cmd_label(args) -> None:
    from jepa_pusht.labels import build_labels

    build_labels(
        _data(args),
        args.work / "teacher",
        args.work / "labels",
        expert=args.expert,
        augmented=args.augmented,
    )


def cmd_train(args) -> None:
    from jepa_pusht.train import LabelSet, TrainConfig, train

    config = TrainConfig.load(args.config)
    labels = LabelSet(
        _data(args), args.work / "labels", config.expert_shards, config.augmented_shards
    )
    out = args.work / "runs" / config.name
    write_json(
        out / "manifest.json",
        manifest(
            config=config.to_dict(),
            expert_shards=labels.expert_shards,
            augmented_shards=labels.augmented_shards,
            frames=len(labels.image),
        ),
    )
    train(config, labels, out)


def cmd_export(args) -> None:
    from jepa_pusht.export import export_student
    from jepa_pusht.student import load_checkpoint
    from jepa_pusht.train import LabelSet

    run = args.work / "runs" / args.name
    student, extra = load_checkpoint(run / "final.pt")
    labels = LabelSet(_data(args), args.work / "labels", 2, 2)
    calibration = labels.train_starts[:: max(1, len(labels.train_starts) // 2048)]
    file = export_student(
        student,
        bits=extra["bits"],
        images=labels.image[calibration],
        blocks=labels.blocks_for(calibration),
        action_mean=labels.action_mean,
        action_std=labels.action_std,
        cem=CemConfig(*args.cem),
    )
    MODELS.mkdir(exist_ok=True)
    (MODELS / f"{args.name}.jepa").write_bytes(file.raw)
    history = [json.loads(line) for line in open(run / "metrics.jsonl")]
    write_json(
        MODELS / f"{args.name}.json",
        {
            "file": f"{args.name}.jepa",
            "sha256": sha256_bytes(file.raw),
            "bytes": file.byte_accounting(),
            "bits": extra["bits"],
            "cem": vars(file.header.cem),
            "dev_metrics": {k: v for k, v in history[-1].items() if k.startswith("dev_")},
            "dev_curve": [
                {k: r[k] for k in r if k in ("phase", "step") or k.startswith("dev_")}
                for r in history
                if "dev_enc" in r
            ],
            "training": json.loads((run / "manifest.json").read_text()),
        },
    )
    print(json.dumps(file.byte_accounting()))


def _result_path(system: str, tasks: str, label: str) -> Path:
    return RESULTS / tasks / f"{system}{'-' + label if label else ''}.json"


def cmd_eval(args) -> None:
    from jepa_pusht.evaluate import (
        ConstantPolicy,
        ReplayPolicy,
        StudentPolicy,
        evaluate,
        teacher_policy,
    )  # fmt: skip

    data = _data(args)
    tasks = TASKS[args.tasks](data, args.n)
    settings: dict = {}
    if args.system == "teacher":
        policy = teacher_policy(args.work / "teacher", data, seed=args.seed)
    elif args.system == "no-op":
        policy = ConstantPolicy()
    elif args.system == "replay":
        policy = ReplayPolicy(data, tasks)
    else:
        file = load(MODELS / f"{args.system}.jepa")
        if args.no_proposal:
            file = file.without_proposal()
        cem = CemConfig(*args.cem) if args.cem else file.header.cem
        policy = StudentPolicy(
            file, tasks, cem=cem, execute_blocks=args.execute_blocks, seed=args.seed,
            workers=args.workers,
        )  # fmt: skip
        settings = {"model_sha256": sha256_bytes(file.raw), "cem": vars(cem),
                    "proposal": file.header.has_proposal,
                    "execute_blocks": args.execute_blocks, "seed": args.seed}  # fmt: skip
    report = evaluate(policy, data, tasks)
    print({k: v for k, v in report.items() if k != "outcomes"})
    write_json(
        _result_path(args.system, args.tasks, args.label),
        {"system": args.system, **settings, **report, "manifest": manifest()},
    )


def cmd_eval_port(args) -> None:
    """Run a model in the browser demo's simulator, on dev tasks."""
    from jepa_pusht.evaluate import evaluate_port

    file, data = load(MODELS / f"{args.system}.jepa"), _data(args)
    report = evaluate_port(file, data, TASKS["dev"](data, None))
    print({k: v for k, v in report.items() if k != "outcomes"})
    record = {"system": args.system, "model_sha256": sha256_bytes(file.raw), **report}
    write_json(
        _result_path(args.system, "dev", "rust-simulator"), {**record, "manifest": manifest()}
    )


def cmd_gate(args) -> None:
    """Fail unless a model clears its size and success thresholds and matches its record."""
    gate = json.loads((MODELS / "gate.json").read_text())
    name = gate["model"]
    raw = (MODELS / f"{name}.jepa").read_bytes()
    result = json.loads(_result_path(name, gate["tasks"], "").read_text())
    checks = {
        "file hash matches registry": sha256_bytes(raw)
        == json.loads((MODELS / f"{name}.json").read_text())["sha256"],
        "result was measured on this file": result["model_sha256"] == sha256_bytes(raw),
        f"size <= {gate['max_bytes']} bytes": len(raw) <= gate["max_bytes"],
        f"evaluated on >= {gate['min_n']} tasks": result["n"] >= gate["min_n"],
        f"Wilson lower bound >= {gate['min_wilson_low']}": result["wilson_95"][0]
        >= gate["min_wilson_low"],
    }
    for text, ok in checks.items():
        print(f"{'PASS' if ok else 'FAIL'}  {text}")
    if not all(checks.values()):
        raise SystemExit(1)


def cmd_report(args) -> None:
    from jepa_pusht.report import update_readme

    update_readme(check=args.check)


def cmd_demo(args) -> None:
    """Copy a model and the first N held-out test tasks into the browser demo."""
    data = _data(args)
    tasks = TASKS["test"](data, args.n)
    rows = []
    for episode, start in zip(tasks.episode, tasks.start):
        at = data.offset[episode] + start
        rows.append(
            {
                "id": int(episode) * 1000 + int(start),
                "start": data.state[at].astype(float).tolist(),
                "goal": data.state[at + GOAL_OFFSET].astype(float).tolist(),
            }
        )
    web = REPO / "web"
    (web / "model.jepa").write_bytes((MODELS / f"{args.name}.jepa").read_bytes())
    (web / "tasks.json").write_text("[\n" + ",\n".join(map(json.dumps, rows)) + "\n]\n")


def cmd_fixture(args) -> None:
    """Write the random-weight fixture and the golden plans every runtime must reproduce."""
    import torch

    from jepa_pusht.export import export_student
    from jepa_pusht.integer import IntegerModel
    from jepa_pusht.native import NativeSim
    from jepa_pusht.student import Student, StudentConfig

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    student = Student(StudentConfig(32, (8, 16, 16, 16), 32, 16))
    torch.nn.init.normal_(student.pred[2].weight, std=0.1)
    images = rng.integers(0, 256, (16, 64, 64, 3), dtype=np.uint8)
    file = export_student(
        student, bits=8, images=images, blocks=rng.normal(size=(16, 5, 10)).astype(np.float32),
        action_mean=np.zeros(2), action_std=np.full(2, 0.2), cem=CemConfig(64, 8, 4), smoke=True,
    )  # fmt: skip
    out = REPO / "fixtures"
    out.mkdir(exist_ok=True)
    (out / "random.jepa").write_bytes(file.raw)

    tasks = json.loads((REPO / "web" / "tasks.json").read_text())[:3]
    sim, golden = NativeSim(), []
    for path in ("fixtures/random.jepa", "web/model.jepa"):
        reference = IntegerModel(load(REPO / path))
        cases = []
        for seed, task in enumerate(tasks):
            obs, goal = (sim.render(np.array(task[k]), 64) for k in ("start", "goal"))
            digest = reference.plan(obs, goal, seed).hash
            cases.append(
                {"start": task["start"], "goal": task["goal"], "seed": seed, "plan_sha256": digest}
            )
        golden.append({"model": path, "cases": cases})
    write_json(out / "golden.json", golden)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="jepa-pusht", description=__doc__.splitlines()[0])
    parser.add_argument("--work", type=Path, default=REPO / "work", help="large-artifact directory")
    sub = parser.add_subparsers(required=True)

    def stage(name: str, run, **kwargs):
        p = sub.add_parser(name, help=(run.__doc__ or "").strip() or None, **kwargs)
        p.set_defaults(run=run)
        return p

    stage("data", cmd_data)
    p = stage("label", cmd_label)
    p.add_argument("--expert", type=int, default=36, help="shards of recorded trajectories")
    p.add_argument("--augmented", type=int, default=36, help="shards of transformed ones")
    p = stage("train", cmd_train)
    p.add_argument("config", type=Path)
    p = stage("export", cmd_export)
    p.add_argument("name")
    p.add_argument("--cem", type=int, nargs=3, default=(300, 30, 30), metavar=("N", "K", "ITERS"))
    p = stage("eval", cmd_eval)
    p.add_argument("system", help="a model name, 'teacher', 'no-op' or 'replay'")
    p.add_argument("--tasks", choices=TASKS, default="official")
    p.add_argument("--n", type=int)
    p.add_argument("--cem", type=int, nargs="+", help="samples elites iters [init_std]")
    p.add_argument("--execute-blocks", type=int, default=1)
    p.add_argument("--no-proposal", action="store_true", help="start CEM from a zero mean")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--label", default="", help="suffix for the result file")
    p = stage("eval-port", cmd_eval_port)
    p.add_argument("system")
    stage("gate", cmd_gate)
    p = stage("report", cmd_report)
    p.add_argument("--check", action="store_true", help="fail if the README is out of date")
    stage("fixture", cmd_fixture)
    p = stage("demo", cmd_demo)
    p.add_argument("name")
    p.add_argument("--n", type=int, default=50)

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
