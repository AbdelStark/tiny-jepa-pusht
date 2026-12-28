"""Generate the README's tables and figures from results/ and models/.

`jepa-pusht report --check` fails when the README no longer matches the recorded results, so a
number cannot be typed in by hand.
"""

from __future__ import annotations

import json
import re

import numpy as np

from jepa_pusht.metrics import mcnemar_exact
from jepa_pusht.provenance import REPO
from jepa_pusht.spec import TEACHER_BYTES

SYSTEMS = [
    ("LeWM teacher, upstream planner", "teacher"),
    ("**Student, int8**", "z96_int8"),
    ("Student, int4", "z96_int4"),
    ("No-op", "no-op"),
]


def result(tasks: str, name: str) -> dict | None:
    path = REPO / "results" / tasks / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def model_bytes(name: str) -> int | None:
    if name == "teacher":
        return TEACHER_BYTES
    path = REPO / "models" / f"{name}.json"
    return json.loads(path.read_text())["bytes"]["total"] if path.exists() else None


def success(r: dict | None) -> str:
    if r is None:
        return "–"
    low, high = (100 * v for v in r["wilson_95"])
    return f"{100 * r['success_rate']:.0f}% ({r['successes']}/{r['n']}) [{low:.0f}, {high:.0f}]"


def size(count: int | None) -> str:
    if count is None:
        return "–"
    return f"{count / 1e6:.1f} MB" if count >= 1e6 else f"{count / 1e3:.0f} kB"


def table(header: list[str], rows: list[list[str]]) -> str:
    align = ["---"] + ["---:"] * (len(header) - 1)
    return "\n".join("| " + " | ".join(row) + " |" for row in [header, align, *rows])


def outcomes(r: dict) -> np.ndarray:
    return np.array(list(r["outcomes"])) == "1"
