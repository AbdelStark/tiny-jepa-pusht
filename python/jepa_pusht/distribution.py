"""A valid inventory can withhold distribution. Only explicit per-asset grants clear it."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from jepa_pusht import data, motion, teacher
from jepa_pusht.provenance import (
    checked_ref,
    fields,
    logical,
    read_json,
    resolve_output,
    sha256_file,
    verify_ref,
)
from jepa_pusht.records import exact, require
from jepa_pusht.registry import GRAPH

INVENTORY = "docs/distribution.json"
PRIVATE = {"work/expert": data.REVISION, "work/teacher": teacher.TEACHER_REVISION}
PINNED = ("LICENSE", "rust/Cargo.lock", "web/jepa_pusht.wasm", "web/tasks.json")
PORTS = {"rust/src/sim.rs", "python/jepa_pusht/render.py"}


def inventory(root: Path) -> dict[str, dict[str, Any]]:
    obj = fields(read_json(resolve_output(root, INVENTORY)), "assets notice", kind="distribution")
    notice = checked_ref(obj["notice"])
    exact(notice["path"], "NOTICE", "notice")
    verify_ref(resolve_output(root, "NOTICE"), notice)
    lock = tomllib.loads(resolve_output(root, "rust/Cargo.lock").read_text())
    dependencies = {"crates/" + p["name"]: p["version"] for p in lock["package"] if "source" in p}
    expected = set(PRIVATE) | set(PINNED) | PORTS | set(dependencies) | {GRAPH, motion.GRAPH}
    items = {}
    require(isinstance(obj["assets"], list), "inventory")
    for item in obj["assets"]:
        fields(item, "asset source revision license notice reviewed_by redistribute")
        name = logical(item["asset"])
        require(name not in items and name in expected, "asset")
        require(
            all(
                isinstance(item[k], str) and item[k].strip()
                for k in ("revision", "license", "source")
            ),
            "terms",
        )
        require(
            type(item["redistribute"]) is bool and isinstance(item["reviewed_by"], str), "decision"
        )
        exact(item["notice"], "LICENSE" if name == "LICENSE" else "NOTICE", "notice")
        if name in PRIVATE:
            exact([item["revision"], item["redistribute"]], [PRIVATE[name], False], "private")
        if name in dependencies:
            exact(item["revision"], dependencies[name], "crate")
        if name == "LICENSE":
            exact([item["license"], item["revision"]], ["MIT", sha256_file(root / name)], "license")
        if item["redistribute"]:
            require(
                item["reviewed_by"] == "@AbdelStark"
                and item["license"] not in ("NOASSERTION", "NONE"),
                "approval",
                "E_GATE",
            )
            if name in (*PINNED, GRAPH, motion.GRAPH):
                exact(item["revision"], sha256_file(resolve_output(root, name)), "reviewed_bytes")
        items[name] = item
    exact(sorted(items), sorted(expected), "inventory")
    return items


def cleared(root: Path) -> bool:
    return all(row["redistribute"] for name, row in inventory(root).items() if name not in PRIVATE)


def check_staged_notices(root: Path, unpacked: Path) -> None:
    for name in ("NOTICE", "LICENSE"):
        exact(
            sha256_file(resolve_output(unpacked, name)),
            sha256_file(resolve_output(root, name)),
            "notice",
        )
