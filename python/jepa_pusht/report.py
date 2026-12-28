"""Generate the README's tables and figures from results/ and models/.

`jepa-pusht report --check` fails when the README no longer matches the recorded results, so a
number in a generated block cannot be typed in by hand.
"""

from __future__ import annotations

import json
import re

import numpy as np

from jepa_pusht.metrics import mcnemar_exact
from jepa_pusht.provenance import REPO
from jepa_pusht.spec import TEACHER_BYTES

README = REPO / "README.md"
FIGURES = REPO / "docs" / "figures"
MAIN = "z96_int8"

SYSTEMS = [
    ("LeWM teacher, upstream planner", "teacher"),
    ("**Student, int8**", MAIN),
    ("Student, int4", "z96_int4"),
    ("No-op", "no-op"),
]
ABLATIONS = [
    ("Shipped configuration", MAIN),
    ("int4 weights", "z96_int4"),
    ("No symmetry augmentation", f"{MAIN}_expert_only"),
    ("No teacher (JEPA from scratch)", f"{MAIN}_no_teacher"),
    ("No proposal network", f"{MAIN}-no-proposal"),
    ("Proposal network alone, no search", f"{MAIN}-proposal-only"),
    ("Replan every 5 steps instead of 25", f"{MAIN}-replan-5"),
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
    return f"{100 * r['success_rate']:.0f}% ({r['successes']}/{r['n']}), {low:.0f}–{high:.0f}"


def size(count: int | None) -> str:
    if count is None:
        return "–"
    return f"{count / 1e6:.1f} MB" if count >= 1e6 else f"{count / 1e3:.0f} kB"


def latency(r: dict | None) -> str:
    if r is None or "plan_ms_median" not in r:
        return "–"
    ms = r["plan_ms_median"]
    return f"{ms / 1e3:.1f} s" if ms >= 1e3 else f"{ms:.0f} ms"


def table(header: list[str], rows: list[list[str]]) -> str:
    align = ["---"] + ["---:"] * (len(header) - 1)
    return "\n".join("| " + " | ".join(row) + " |" for row in [header, align, *rows])


def paired(a: dict, b: dict) -> tuple[int, int, float]:
    """(solved only by a, only by b, McNemar p) on the tasks both ran; draws are nested."""
    if a["tasks"] != b["tasks"]:
        raise ValueError("results come from different task sets")
    n = min(a["n"], b["n"])
    x, y = (np.array(list(r["outcomes"][:n])) == "1" for r in (a, b))
    return int((x & ~y).sum()), int((y & ~x).sum()), mcnemar_exact(x, y)


def results_block() -> str:
    rows = []
    for label, name in SYSTEMS:
        official, test = result("official", name), result("test", name)
        if official or test:
            rows.append(
                [label, size(model_bytes(name)), success(official), success(test),
                 latency(official or test)]
            )  # fmt: skip
    return table(["System", "Size", "Official, 50 tasks", "Held-out demos", "Median plan"], rows)


def ablations_block() -> str:
    base = result("test", MAIN)
    rows = []
    for label, name in ABLATIONS:
        if (r := result("test", name)) is None:
            continue
        lost, gained, p = paired(base, r)
        change = "" if name == MAIN else f"+{gained} / −{lost}"
        rows.append([label, success(r), change, "" if name == MAIN else f"{p:.2g}"])
    return table(["Variant", "Held-out demos", "Tasks gained / lost", "McNemar p"], rows)


def budget_points() -> list[dict]:
    paths = (REPO / "results" / "dev").glob(f"{MAIN}-cem-*.json")
    points = [json.loads(p.read_text()) for p in paths]
    return sorted(points, key=lambda r: r["cem"]["samples"] * r["cem"]["iters"])


def budget_block() -> str:
    rows = [
        [f"{r['cem']['samples']} × {r['cem']['iters']}", str(r["cem"]["elites"]),
         f"{r['cem']['samples'] * r['cem']['iters']:,}", success(r), latency(r)]
        for r in budget_points()
    ]  # fmt: skip
    return table(["Samples × iterations", "Elites", "Rollouts", "Dev success", "Median plan"], rows)


BLOCKS = {"results": results_block, "ablations": ablations_block, "budget": budget_block}


def render(text: str) -> str:
    for name, build in BLOCKS.items():
        begin, end = f"<!-- BEGIN {name} -->", f"<!-- END {name} -->"
        if begin not in text or end not in text:
            raise SystemExit(f"README.md has no {name} block")
        pattern = re.escape(begin) + ".*?" + re.escape(end)
        body = f"{begin}\n{build()}\n{end}"
        text = re.sub(pattern, lambda _, body=body: body, text, flags=re.DOTALL)
    return text


def update_readme(check: bool = False) -> None:
    current = README.read_text()
    updated = render(current)
    if check:
        if updated != current:
            raise SystemExit("README.md is out of date; run `make report`")
        print("README matches results/")
        return
    README.write_text(updated)
    print("README updated")
