"""Build and validate a directory of self-contained demo assets."""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from jepa_pusht import motion
from jepa_pusht.data import TASK_DIGESTS, ExpertData
from jepa_pusht.errors import fail
from jepa_pusht.format import MAX_FILE, parse
from jepa_pusht.gate import verified_evidence
from jepa_pusht.pipeline import Stage
from jepa_pusht.provenance import (
    COMMIT,
    Ref,
    byte_ref,
    checked_ref,
    describe_host,
    encode,
    fields,
    read_json,
    ref,
    reservation,
    resolve_output,
    sha256_bytes,
    sync_dir,
    verify_ref,
    write_bytes,
    write_json,
)
from jepa_pusht.records import MODEL, exact, hashed, integer, require
from jepa_pusht.registry import GRAPH, REGISTRY, read_registry
from jepa_pusht.results import GATE

TASKS_SHA = "7ce070af74c2664f6e0af5208a756c188ca630c4de97cd4652fe711376361886"
FILES = {"model": "model.jepa", "module": "jepa_pusht.wasm", "tasks": "tasks.json"}
LIMITS = {"model": MAX_FILE, "module": 160 << 10, "tasks": 64 << 10}
RUNTIME_SOURCES = (
    "rust/src",
    "rust/.cargo/config.toml",
    "rust/Cargo.toml",
    "rust/Cargo.lock",
    "rust-toolchain.toml",
)


def runtime_commit(root: Path) -> str:
    out = subprocess.run(
        ["git", "-C", str(root), "log", "-1", "--format=%H", "--", *RUNTIME_SOURCES],
        check=True,
        text=True,
        capture_output=True,
    )
    value = out.stdout.strip()
    require(bool(COMMIT.fullmatch(value)), "runtime_commit")
    return value


def validate_tasks(obj: Any) -> list[dict[str, Any]]:
    tasks = fields(obj, "pairs_sha256 selection_seed rows", kind="demo_tasks")
    exact([tasks["pairs_sha256"], tasks["selection_seed"]], [TASK_DIGESTS["test"], 0], "selection")
    rows = tasks["rows"]
    if not isinstance(rows, list) or not 1 <= len(rows) <= 50:
        fail("E_SCHEMA", "tasks")
    ids = set()
    for item in rows:
        row = fields(item, "id start goal")
        ids.add(integer(row["id"], "id"))
        for key in ("start", "goal"):
            state = row[key]
            require(
                isinstance(state, list)
                and len(state) == 7
                and all(type(x) is float and math.isfinite(x) for x in state)
                and 0 <= state[4] < math.tau,
                key,
            )
    require(len(ids) == len(rows), "ids")
    return rows


def selection(data: ExpertData, n: int) -> dict[str, Any]:
    integer(n, "n", 1, 50)
    pairs = data.selection("test")[0].pairs()
    rows = []
    for i in np.random.default_rng(0).permutation(500)[:n]:
        episode, step = pairs[i]
        at = int(data.offset[episode]) + step
        rows.append(
            dict(
                id=episode * 1000 + step,
                start=data.state[at].astype(float).tolist(),
                goal=data.state[at + 25].astype(float).tolist(),
            )
        )
    tasks = dict(
        schema=1, kind="demo_tasks", pairs_sha256=TASK_DIGESTS["test"], selection_seed=0, rows=rows
    )
    validate_tasks(tasks)
    if n == 50:
        exact(sha256_bytes(encode(tasks)), TASKS_SHA, "selection")
    return tasks


def make_bundle(
    directory: Path, commit: str, status: str, registry: str | None = None, gate: str | None = None
) -> dict[str, Any]:
    refs = {key: ref(resolve_output(directory, name), "web/" + name) for key, name in FILES.items()}
    return {
        "schema": 1,
        "kind": "bundle",
        **refs,
        "status": status,
        "registry_sha256": registry,
        "gate_sha256": gate,
        "runtime_commit": commit,
    }


def validate_bundle(
    directory: Path, *, root: Path | None = None, release: bool = False
) -> dict[str, Any]:
    metadata = read_json(resolve_output(directory, "bundle.json"), limit=64 << 10)
    obj = fields(
        metadata,
        "model module tasks status registry_sha256 gate_sha256 runtime_commit",
        kind="bundle",
    )
    require(
        isinstance(obj["runtime_commit"], str) and bool(COMMIT.fullmatch(obj["runtime_commit"])),
        "runtime_commit",
    )
    for key, name in FILES.items():
        item = checked_ref(obj[key])
        exact(item["path"], "web/" + name, key)
        require(0 < item["size"] <= LIMITS[key], key, "E_LIMIT")
        verify_ref(resolve_output(directory, name), item)
    graph = parse((directory / FILES["model"]).read_bytes())
    require(
        (directory / FILES["module"]).read_bytes().startswith(b"\0asm\x01\0\0\0"),
        "module",
        "E_FORMAT",
    )
    rows = validate_tasks(read_json(directory / FILES["tasks"], limit=64 << 10))
    status = obj["status"]
    require(status in ("fixture", "candidate", "released"), "status")
    exact(status == "fixture", graph.header.is_smoke, "smoke")
    if len(rows) == 50:
        exact(obj["tasks"]["sha256"], TASKS_SHA, "selection")
    for key in ("registry_sha256", "gate_sha256"):
        if obj[key] is not None:
            hashed(obj[key], key)
    if release:
        require(status == "released", "status", "E_GATE")
    if status == "released":
        require(
            len(rows) == 50
            and obj["registry_sha256"] is not None
            and obj["gate_sha256"] is not None,
            "release",
            "E_GATE",
        )
    if root is not None:
        exact(obj["runtime_commit"], runtime_commit(root), "runtime_commit")
        current = (root / motion.REGISTRY).exists() and obj["registry_sha256"] == ref(
            resolve_output(root, motion.REGISTRY), motion.REGISTRY
        )["sha256"]
        if release:
            require(current, "release_model", "E_GATE")
        registry, gate = (motion.REGISTRY, motion.GATE) if current else (REGISTRY, GATE)
        for key, path in (("registry_sha256", registry), ("gate_sha256", gate)):
            if obj[key] is not None:
                exact(obj[key], ref(resolve_output(root, path), path)["sha256"], key)
        if obj["registry_sha256"] is not None:
            entry = motion.verify(root) if current else read_registry(root)
            exact(obj["model"]["sha256"], entry["file"]["sha256"], "model")
        if status == "released":
            verified_evidence(root, promote=True)
    return obj


def _recover(root: Path) -> Path:
    current = resolve_output(root, "web")
    backup = resolve_output(root, "build/previous-web")
    if backup.exists() and not current.exists():
        validate_bundle(backup)
        os.replace(backup, current)
        sync_dir(root)
    return current


def install(
    root: Path,
    updates: dict[str, bytes],
    status: str,
    commit: str,
    registry: str | None = None,
    gate: str | None = None,
) -> list[Ref]:
    """Stage in a sibling, verify the receipt last and keep one complete rollback copy."""
    with reservation(root / "web"):
        current = _recover(root)
        require(all(name in FILES.values() for name in updates), "asset")
        if any(path.is_symlink() for path in current.rglob("*")):
            fail("E_CONFIG", "assets")
        backup = resolve_output(root, "build/previous-web")
        backup.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root, prefix=".web-") as tmp:
            new = Path(tmp) / "web"
            shutil.copytree(current, new)
            for name, raw in updates.items():
                write_bytes(new / name, raw)
            meta = make_bundle(new, commit, status, registry, gate)
            receipt = write_json(new / "bundle.json", meta, name="web/bundle.json")
            validate_bundle(new, root=root)
            if (current / "bundle.json").read_bytes() == encode(meta):
                validate_bundle(current, root=root)
                return [meta[k] for k in FILES] + [receipt]
            if backup.exists():
                validate_bundle(backup)
                prior = Path(tempfile.mkdtemp(dir=backup.parent, prefix="web-archive-"))
                os.replace(backup, prior / "web")
            os.replace(current, backup)
            try:
                os.replace(new, current)
            except BaseException:
                os.replace(backup, current)
                raise
            sync_dir(root)
            return [meta[k] for k in FILES] + [receipt]


def refresh(root: Path, module: Path) -> None:
    with reservation(root / "web"):
        current = _recover(root)
        obj = validate_bundle(current)
    raw = module.read_bytes()
    commit = runtime_commit(root)
    if obj["runtime_commit"] == commit and byte_ref(raw, "web/" + FILES["module"]) == obj["module"]:
        return
    install(
        root,
        {FILES["module"]: raw},
        obj["status"],
        commit,
        obj["registry_sha256"],
        obj["gate_sha256"],
    )


def run_stage(args: argparse.Namespace, stage: Stage) -> list[Ref]:
    root = stage.root
    with reservation(root / "web"):
        current = _recover(root)
        existing = validate_bundle(current)
    data = ExpertData(resolve_output(stage.work, "expert"))
    records = data.verify_records(stage.work)
    tasks = selection(data, args.n)
    registry = gate = None
    parents = [existing["module"], *records]
    if args.name in (MODEL, motion.MODEL):
        decision, _ = verified_evidence(root, promote=False)
        graph_name, record, policy = GRAPH, REGISTRY, GATE
        if args.name == motion.MODEL:
            motion.verify(root)
            graph_name, record, policy = motion.GRAPH, motion.REGISTRY, motion.GATE
        graph = ref(root / graph_name, graph_name)
        raw = (root / graph_name).read_bytes()
        registry_ref, gate_ref = ref(root / record, record), ref(root / policy, policy)
        registry, gate = registry_ref["sha256"], gate_ref["sha256"]
        parents.extend([registry_ref, gate_ref])
        status = "candidate"
        if decision["passed"] and args.n == 50:
            from jepa_pusht.distribution import cleared

            if cleared(root):
                status = "released"
    else:
        name = f"diagnostics/models/{args.name}.jepa"
        raw = resolve_output(stage.work, name).read_bytes()
        graph = byte_ref(raw, "work/" + name)
        status = "fixture" if parse(raw).header.is_smoke else "candidate"
    exact(byte_ref(raw, graph["path"]), graph, "model")
    if existing["status"] == "released" and status != "released":
        fail("E_GATE", "preserve_release")
    parents.append(graph)
    stage.begin(
        dict(name=args.name, n=args.n, status=status, selection_seed=0),
        parents,
        describe_host("integer", 1, 1),
    )
    return install(
        root,
        {FILES["tasks"]: encode(tasks), FILES["model"]: raw},
        status,
        existing["runtime_commit"],
        registry,
        gate,
    )
