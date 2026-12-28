"""Build, evaluate and verify a local integer Push-T controller."""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from typing import NoReturn

from jepa_pusht.errors import Invalid, classify, fail
from jepa_pusht.pipeline import Stage, protocol_streams, send
from jepa_pusht.provenance import (
    STAGES,
    Ref,
    describe_host,
    ref,
    resolve_output,
    resolve_root,
    valid_name,
)
from jepa_pusht.spec import TASK_COUNTS, valid_cem


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        option = re.search(r"argument (--[a-z-]+):", message)
        fail("E_USAGE", option[1] if option else "arguments")


def _number(text: str) -> int:
    if not re.fullmatch(r"[0-9]{1,10}", text):
        raise argparse.ArgumentTypeError("expected an unsigned decimal")
    return int(text)


def _name(text: str) -> str:
    try:
        return valid_name(text)
    except Invalid as error:
        raise argparse.ArgumentTypeError("invalid name") from error


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = Parser(prog="jepa-pusht", description=__doc__, allow_abbrev=False)
    parser.add_argument("--work", type=Path, help="directory for large private artifacts")
    sub = parser.add_subparsers(dest="command", required=True)
    commands = {k: sub.add_parser(k, allow_abbrev=False) for k in STAGES}
    for cmd in ("train", "label"):
        commands[cmd].add_argument("--shards", type=_number)
    commands["train"].add_argument("config", type=Path)
    for cmd in ("export", "demo"):
        commands[cmd].add_argument("name", type=_name)
    commands["export"].add_argument("--cem", type=_number, nargs=3, default=[300, 30, 30])
    commands["demo"].add_argument("--n", type=_number, default=50)
    p = commands["eval"]
    p.add_argument("system", type=lambda s: s if s in ("teacher", "no-op") else _name(s))
    p.add_argument("--tasks", choices=TASK_COUNTS, default="official")
    p.add_argument("--n", type=_number)
    p.add_argument("--cem", type=_number, nargs="+", help="samples elites iters [init_std]")
    p.add_argument("--execute-blocks", type=_number)
    p.add_argument("--seed", type=_number)
    p.add_argument("--workers", type=_number)
    p.add_argument("--label", type=_name)
    commands["report"].add_argument("--check", action="store_true")

    switches = [s.partition("=")[0] for s in argv if s.startswith("--")]
    if len(set(switches)) != len(switches):
        fail("E_USAGE", "duplicate")
    args = parser.parse_args(argv)
    if getattr(args, "shards", None) is not None and not 1 <= args.shards <= 66:
        fail("E_USAGE", "shards")
    if getattr(args, "cem", None) is not None and (
        len(args.cem) not in (3, 4) or not valid_cem(*args.cem)
    ):
        fail("E_USAGE", "cem")
    if args.command == "demo" and not 1 <= args.n <= 50:
        fail("E_USAGE", "n")
    if args.command == "eval":
        total = TASK_COUNTS[args.tasks]
        if args.n is None:
            args.n = total
        if not 1 <= args.n <= total:
            fail("E_USAGE", "n")
        if args.system in ("teacher", "no-op"):
            if any(x is not None for x in (args.cem, args.execute_blocks, args.workers)):
                fail("E_USAGE", "system")
            if args.system == "no-op" and args.seed is not None:
                fail("E_USAGE", "seed")
        else:
            args.execute_blocks = 5 if args.execute_blocks is None else args.execute_blocks
            args.workers = 4 if args.workers is None else args.workers
            if not 1 <= args.execute_blocks <= 5 or not 1 <= args.workers <= 32:
                fail("E_USAGE", "planner")
        if args.system != "no-op":
            args.seed = 42 if args.seed is None else args.seed
            if not 0 <= args.seed < 2**24:
                fail("E_USAGE", "seed")
        if not args.label and (
            args.n != total
            or args.cem is not None
            or args.execute_blocks not in (None, 5)
            or args.seed not in (None, 42)
            or args.workers not in (None, 4)
        ):
            fail("E_USAGE", "label")
    return args


def configure_cpu(threads: int) -> None:
    import torch

    torch.set_num_threads(threads)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def inputs(args: argparse.Namespace, stage: Stage) -> list[Ref]:
    from jepa_pusht import teacher
    from jepa_pusht.data import SOURCES, ExpertData, download

    expert = resolve_output(stage.work, "expert")
    model = resolve_output(stage.work, "teacher")
    pins = [*SOURCES, *teacher.FILES]
    if args.command == "data":
        stage.begin({"pins": pins}, [], describe_host("integer", 1, 1))
        download(expert)
        teacher.download_teacher(model)
        teacher.verify_teacher(model)
        return [*pins, *ExpertData(expert).verify_records(stage.work, create=True)]

    from jepa_pusht import labels

    data = ExpertData(expert)
    records = data.verify_records(stage.work)
    count = args.shards or len(labels.plan_shards(data))
    threads = min(12, os.cpu_count() or 1)
    configure_cpu(threads)
    out = resolve_output(stage.work, "labels")
    stage.begin(
        {**labels.settings(), "shards": count, "render_workers": 1},
        [*pins, records[0]],
        describe_host("bf16", threads, 1),
    )
    labels.build_labels(data, model, out, max_shards=count)
    return [
        ref(out / f"shard-{i:03d}.json", f"work/labels/shard-{i:03d}.json") for i in range(count)
    ]


def dispatch(args: argparse.Namespace, stage: Stage) -> list[Ref]:
    if args.command in ("data", "label"):
        return inputs(args, stage)
    if args.command == "train":
        from jepa_pusht.train import run_stage
    elif args.command == "export":
        from jepa_pusht.export import run_stage
    elif args.command == "eval":
        from jepa_pusht.evaluate import run_stage
    elif args.command == "fixture":
        from jepa_pusht.fixtures import run_stage
    elif args.command == "demo":
        from jepa_pusht.bundle import run_stage
    elif args.command == "gate":
        from jepa_pusht.gate import run_stage
    else:
        from jepa_pusht.report import run_stage
    return run_stage(args, stage)


def work_directory(root: Path, work: Path | None) -> Path:
    path = work if work is not None else root / "work"
    if path.is_symlink() or (path.exists() and not path.is_dir()):
        fail("E_CONFIG", "work")
    path = path.resolve()
    if root.is_relative_to(path) or any(
        path.is_relative_to(root / key)
        for key in ("python", "rust", "results", "models", "web", ".git", "fixtures")
    ):
        fail("E_CONFIG", "work")
    return path


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    name = next((s for s in argv if s in STAGES), "build")
    stage = None
    try:
        args = parse_args(argv)
        name = args.command
    except SystemExit as exc:
        return int(exc.code or 0)
    except (Exception, KeyboardInterrupt) as exc:
        error = classify(exc)
        send(sys.stderr, error.record(name))
        return error.status
    with protocol_streams() as (out, err):
        try:
            root = resolve_root(Path.cwd())
            stage = Stage(root, work_directory(root, args.work), name, err)
            with stage.active():
                send(out, stage.finish(dispatch(args, stage)))
            return 0
        except (Exception, KeyboardInterrupt) as exc:
            error = classify(exc)
            send(err, error.record(name, stage.run_id if stage else None))
            return error.status


if __name__ == "__main__":
    raise SystemExit(main())
