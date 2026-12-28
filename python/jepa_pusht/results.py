"""Bind task rows, policy inputs and summaries to a single completed evaluation."""

from __future__ import annotations

import argparse
import os
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any

from jepa_pusht import teacher
from jepa_pusht.data import SOURCES, SPLIT_DIGEST, TASK_DIGESTS, ExpertData
from jepa_pusht.errors import fail
from jepa_pusht.format import CemConfig, load
from jepa_pusht.metrics import ResultRecord, bits, by_demo, summarize, timings
from jepa_pusht.native import library_path
from jepa_pusht.pipeline import Stage
from jepa_pusht.provenance import (
    COMMIT,
    Ref,
    describe_host,
    digest,
    fields,
    read_json,
    ref,
    reservation,
    resolve_output,
    sha256_bytes,
    validate_manifest,
    verify_ref,
    write_json,
)
from jepa_pusht.records import (
    BUDGET,
    DEMO_DIGESTS,
    MODEL,
    PROTOCOL,
    exact,
    hashed,
    integer,
    lookup,
    require,
    scalar,
)
from jepa_pusht.registry import (
    GRAPH,
    REGISTRY,
    SPLIT,
    check_run,
    check_split,
    published,
    read_registry,
    revision_bytes,
)
from jepa_pusht.spec import TASK_COUNTS

GATE = "models/gate.json"
RUNTIME = "work/runtime/native"
CONTROL = {
    "samples": 300,
    "elites": 30,
    "iters": 30,
    "init_std": 1,
    "batch": 1,
    "horizon": 5,
    "block": 5,
    "precision": "bf16",
}
SELECTIONS = (
    ("dev", MODEL),
    ("official", "no-op"),
    ("official", "teacher"),
    ("official", MODEL),
    ("test", "no-op"),
    ("test", MODEL),
)
KEYS = """protocol system tasks pairs_sha256 split_sha256 model_sha256 runtime_sha256
          policy n successes success_rate wilson_95 outcomes by_demo wall_seconds plans manifest"""


def gate_policy(sha256: str) -> dict[str, Any]:
    return {
        "schema": 1,
        "kind": "gate",
        "model": MODEL,
        "tasks": "test",
        "max_bytes": 182384,
        "min_n": 500,
        "min_wilson_low": 0.04,
        "require_no_op_win": True,
        "protocol": PROTOCOL,
        "pairs_sha256": TASK_DIGESTS["test"],
        "candidate_sha256": hashed(sha256, "candidate"),
    }


def freeze_commit(root: Path) -> str:
    """Check committed evidence, including dev, before granting access to scored sets."""
    found = subprocess.run(
        ["git", "-C", str(root), "log", "-1", "--format=%H", "--", GATE],
        capture_output=True,
        text=True,
    )
    commit = found.stdout.strip()
    require(not found.returncode and bool(COMMIT.fullmatch(commit)), "freeze", "E_INTEGRITY")
    for path in (
        GATE,
        GRAPH,
        REGISTRY,
        "results/dev/tasks.json",
        "results/dev/demos.json",
        f"results/dev/{MODEL}.json",
    ):
        exact(
            sha256_bytes(revision_bytes(root, commit, path)),
            ref(resolve_output(root, path), path)["sha256"],
            "freeze",
        )
    exact(read_json(root / GATE), gate_policy(ref(root / GRAPH, GRAPH)["sha256"]), "gate")
    return commit


def policy_record(
    system: str,
    *,
    seed: int | None = 42,
    cem: dict[str, Any] | None = None,
    blocks: int | None = 5,
    workers: int | None = 4,
) -> dict[str, Any]:
    student = system not in ("teacher", "no-op")
    return {
        "kind": "student" if student else system,
        "seed": None if system == "no-op" else seed,
        "cem": (cem or BUDGET) if student else None,
        "execute_blocks": blocks if student else None,
        "scaler": "train" if student else ("teacher" if system == "teacher" else None),
        "workers": workers if student else 1,
        "teacher_settings": CONTROL if system == "teacher" else None,
    }


def eval_settings(
    group: str,
    system: str,
    n: int,
    pairs: str,
    policy: dict[str, Any],
    freeze: str | None,
    label: str | None,
) -> dict[str, Any]:
    return {
        "protocol": PROTOCOL,
        "tasks": group,
        "system": system,
        "n": n,
        "label": label,
        "policy": policy,
        "freeze": freeze,
        "sample_seed": 42,
        "reset_seed": 42,
        "goal_offset": 25,
        "eval_budget": 50,
        "max_episode_steps": 100,
        "reset_mode": "wait",
        "image_shape": [224, 224],
        "render": "stored_endpoints",
        "pairs_sha256": pairs,
    }


def summary_check(row: ResultRecord, ids: list[int]) -> None:
    values = bits(row["outcomes"], row["n"])
    stats = summarize(values)
    exact(row["successes"], stats["successes"], "successes")
    exact(row["by_demo"], by_demo(ids, values), "by_demo")
    interval = row["wilson_95"]
    require(isinstance(interval, list) and len(interval) == 2, "wilson")
    for got, want in zip(
        [row["success_rate"], *interval], [stats["success_rate"], *stats["wilson_95"]], strict=True
    ):
        require(abs(scalar(got, "fraction") - want) <= 1e-12, "fraction", "E_EVAL")


def check_timings(row: ResultRecord) -> None:
    scalar(row["wall_seconds"], "wall_seconds", positive=True)
    policy = row["policy"]
    record = row["plans"]
    n = row["n"]
    if policy["kind"] == "no-op":
        exact(record, None, "timing")
        return
    record = fields(record, "unit count p50_ms p95_ms sizes durations_ms")
    sizes = record["sizes"]
    values = record["durations_ms"]
    require(isinstance(sizes, list) and isinstance(values, list), "timing")
    failures = n - int(bits(row["outcomes"], n).sum())
    if policy["kind"] == "teacher":
        unit = "batch"
        require(
            1 <= len(sizes) <= 2
            and sizes[0] == n
            and sizes[-1] <= n
            and sum(sizes) >= n + failures,
            "batch",
        )
    else:
        unit = "plan"
        keep = 5 * integer(policy["execute_blocks"], "blocks", 1, 5)
        rounds = (50 + keep - 1) // keep
        require(
            n + failures * (rounds - 1) <= len(sizes) <= n * rounds and all(x == 1 for x in sizes),
            "plans",
        )
    exact(record, timings(unit, sizes, values), "timing")


def read_selection(root: Path, group: str) -> tuple[list[list[int]], list[int], list[Ref]]:
    tasks, demos = (f"results/{group}/{key}.json" for key in ("tasks", "demos"))
    paths = [resolve_output(root, p) for p in (tasks, demos)]
    a = fields(
        read_json(paths[0]),
        "name split_sha256 sample_seed goal_offset pairs pairs_sha256",
        kind="tasks",
    )
    b = fields(read_json(paths[1]), "ids pairs_sha256", kind="demos")
    pairs, ids = a["pairs"], b["ids"]
    require(
        isinstance(pairs, list)
        and isinstance(ids, list)
        and len(ids) == len(pairs) == TASK_COUNTS[group],
        "population",
    )
    exact(
        [a["name"], a["split_sha256"], a["sample_seed"], a["goal_offset"]],
        [f"{group}-seed42", SPLIT_DIGEST, 42, 25],
        "tasks",
    )
    exact(
        [a["pairs_sha256"], b["pairs_sha256"], digest(pairs), digest(ids)],
        [TASK_DIGESTS[group]] * 3 + [DEMO_DIGESTS[group]],
        "order",
    )
    return pairs, ids, [ref(paths[1], demos), ref(paths[0], tasks)]


def read_result(
    root: Path, group: str, system: str, *, freeze: str | None, statistics: bool = True
) -> ResultRecord:
    """Validate a canonical row, including its material parents, without private work files."""
    require((group, system) in SELECTIONS, "system")
    pairs, ids, outputs = read_selection(root, group)
    record = read_json(resolve_output(root, f"results/{group}/{system}.json"))
    row = ResultRecord(fields(record, KEYS, kind="result"), pairs)
    run = validate_manifest(row["manifest"])
    task_digest = TASK_DIGESTS[group]
    n = TASK_COUNTS[group]
    policy = policy_record(system)
    expected = eval_settings(group, system, n, task_digest, policy, freeze, None)
    exact(
        [
            row[k]
            for k in ("protocol", "tasks", "system", "n", "policy", "pairs_sha256", "split_sha256")
        ],
        [PROTOCOL, group, system, n, policy, task_digest, SPLIT_DIGEST],
        "protocol",
    )
    exact(run["outputs"], outputs, "outputs")
    split = lookup(run["inputs"], SPLIT)
    check_split(published(root, run, "split.json"), split)
    parents = [*SOURCES, split]
    precision = "integer"
    model_hash: str | None = None
    runtime_hash: str | None = None
    if system == "teacher":
        precision = "bf16"
        model_hash = teacher.WEIGHTS_SHA256
        parents.extend(teacher.FILES)
    elif system == MODEL:
        graph = ref(resolve_output(root, GRAPH), GRAPH)
        model_hash = graph["sha256"]
        native = lookup(run["inputs"], RUNTIME)
        require(native["size"] > 0, "runtime")
        runtime_hash = native["sha256"]
        parents.extend([graph, ref(resolve_output(root, REGISTRY), REGISTRY), native])
    exact([row["model_sha256"], row["runtime_sha256"]], [model_hash, runtime_hash], "identity")
    if group != "dev":
        require(freeze is not None and bool(COMMIT.fullmatch(freeze)), "freeze")
        parents.append(ref(resolve_output(root, GATE), GATE))
        require(
            subprocess.run(
                ["git", "-C", str(root), "merge-base", "--is-ancestor", str(freeze), run["commit"]],
                capture_output=True,
            ).returncode
            == 0,
            "freeze",
        )
    else:
        exact(freeze, None, "freeze")
    exact(run["inputs"], sorted(parents, key=lambda r: r["path"]), "parents")
    exact(check_run(root, run, "eval", precision), expected, "settings")
    exact(run["host"]["workers"], policy["workers"], "workers")
    check_timings(row)
    if statistics:
        summary_check(row, ids)
    return row


def run_evaluation(args: argparse.Namespace, stage: Stage) -> list[Ref]:
    from jepa_pusht.cli import configure_cpu
    from jepa_pusht.evaluate import ConstantPolicy, StudentPolicy, evaluate, teacher_policy

    root, work = stage.root, stage.work
    system, group = args.system, args.tasks
    public = args.label is None
    if public and (group, system) not in SELECTIONS:
        fail("E_USAGE", "label")
    data = ExpertData(resolve_output(work, "expert"))
    split = data.verify_records(work)[0]
    episodes, tasks, demos = data.selection(group, args.n)
    inputs = [*SOURCES, split]
    freeze = None
    registered = system == MODEL and (public or (root / GRAPH).exists())
    if registered or (public and group != "dev"):
        read_registry(root)
    if public and group != "dev":
        freeze = freeze_commit(root)
        read_result(root, "dev", MODEL, freeze=None)
        inputs.append(ref(root / GATE, GATE))
    file = None
    runtime_sha = None
    model_sha = None
    cem = None
    if system == "teacher":
        inputs.extend(teacher.FILES)
        model_sha = teacher.WEIGHTS_SHA256
    elif system != "no-op":
        if registered:
            model_path = resolve_output(root, GRAPH)
            graph = ref(model_path, GRAPH)
            inputs.append(ref(resolve_output(root, REGISTRY), REGISTRY))
        else:
            local = f"diagnostics/models/{system}.jepa"
            model_path = resolve_output(work, local)
            graph = ref(model_path, "work/" + local)
        file = load(model_path)
        model_sha = sha256_bytes(file.raw)
        exact(model_sha, graph["sha256"], "model")
        cem = CemConfig(*args.cem) if args.cem else file.header.cem
        runtime = ref(library_path(), RUNTIME)
        runtime_sha = runtime["sha256"]
        inputs.extend([graph, runtime])
    policy = policy_record(
        system,
        seed=args.seed,
        cem=asdict(cem) if cem else None,
        blocks=args.execute_blocks,
        workers=args.workers,
    )
    settings = eval_settings(
        group, system, args.n, tasks["pairs_sha256"], policy, freeze, args.label
    )
    threads = min(os.cpu_count() or 1, 12) if system == "teacher" else 1
    configure_cpu(threads)
    run = stage.begin(
        settings,
        inputs,
        describe_host("bf16" if system == "teacher" else "integer", threads, policy["workers"]),
    )
    if public and run["dirty"]:
        fail("E_INTEGRITY", "dirty")
    location = (
        f"results/{group}/{system}.json"
        if public
        else f"work/diagnostics/{group}/{system}-{args.label}.json"
    )
    path = resolve_output(root, location) if public else resolve_output(work, location[5:])
    with reservation(path.with_suffix(".evaluation")):
        if path.exists():
            fail("E_BUSY", "result")
        controller: Any
        if file is not None:
            controller = StudentPolicy(
                file,
                episodes,
                cem=cem,
                execute_blocks=args.execute_blocks,
                seed=args.seed,
                workers=args.workers,
            )
        elif system == "teacher":
            controller = teacher_policy(resolve_output(work, "teacher"), data, args.seed)
        else:
            controller = ConstantPolicy()
        row = evaluate(controller, data, episodes)
        row.update(
            system=system,
            policy=policy,
            model_sha256=model_sha,
            runtime_sha256=runtime_sha,
            manifest=run,
        )
        exact(
            [row["tasks"], row["pairs_sha256"], row["split_sha256"], row["n"]],
            [group, tasks["pairs_sha256"], SPLIT_DIGEST, args.n],
            "tasks",
        )
        fields(row, KEYS, kind="result")
        summary_check(row, demos["ids"])
        check_timings(row)
        if file is not None:
            verify_ref(library_path(), runtime)
            verify_ref(model_path, graph)
        outputs = []
        for key, obj in (("tasks", tasks), ("demos", demos)):
            if public:
                relative = f"results/{group}/{key}.json"
                destination = resolve_output(root, relative)
            else:
                relative = f"work/stages/eval/{stage.run_id}/{key}.json"
                destination = stage.path / f"{key}.json"
            outputs.append(write_json(destination, obj, name=relative, replace=False))
        stage.commit(outputs)
        if public:
            saved = published(root, run, "split.json")
            write_json(saved, data.split_record(), replace=False)
            verify_ref(saved, split)
            stage.publish_receipt()
        return [write_json(path, row, name=location, replace=False), *outputs]
