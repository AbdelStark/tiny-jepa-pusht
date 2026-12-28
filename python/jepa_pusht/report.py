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
MAIN = "base_int8"

SYSTEMS = [
    ("LeWM teacher, upstream planner", "teacher"),
    ("**Student, base int8**", MAIN),
    ("Student, base int4", "base_int4"),
    ("Student, small int8", "small_int8"),
    ("Student, base int8, LeWM schedule", f"{MAIN}-open-loop"),
    ("Do nothing", "no-op"),
    ("Replay the recorded human actions", "replay"),
]
# (change, variant, what it is compared with)
ABLATIONS = [
    ("Drop symmetry augmentation", "small_int8_expert_only", "small_int8"),
    ("Drop the teacher, train from scratch", "small_int8_no_teacher", "small_int8"),
    ("Small network instead of base", "small_int8", MAIN),
    ("int4 weights instead of int8", "base_int4", MAIN),
    ("Plan once per 25 steps, as LeWM does", f"{MAIN}-open-loop", MAIN),
    ("Drop the proposal network", f"{MAIN}-no-proposal", MAIN),
    ("Proposal network only, no search", f"{MAIN}-proposal-only", MAIN),
]


def result(tasks: str, name: str) -> dict | None:
    path = REPO / "results" / tasks / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def model_bytes(name: str) -> int | None:
    name = name.split("-")[0]
    if name == "teacher":
        return TEACHER_BYTES
    path = REPO / "models" / f"{name}.json"
    return json.loads(path.read_text())["bytes"]["total"] if path.exists() else None


def success(r: dict | None) -> str:
    if r is None:
        return "–"
    low, high = (100 * v for v in r["wilson_95"])
    return f"{100 * r['success_rate']:.1f}% ({r['successes']}/{r['n']}) [{low:.0f}, {high:.0f}]"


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
                 latency(test or official)]
            )  # fmt: skip
    return table(["System", "Size", "Official, 50 tasks", "Held-out demos", "Median plan"], rows)


def ablations_block() -> str:
    rows = []
    for change, name, baseline in ABLATIONS:
        variant, base = result("test", name), result("test", baseline)
        if variant is None or base is None:
            continue
        lost, gained, p = paired(base, variant)
        before, after = (f"{100 * r['success_rate']:.0f}%" for r in (base, variant))
        rows.append([change, before, after, f"+{gained} / −{lost}",
                     "< 0.001" if p < 0.001 else f"{p:.2g}"])  # fmt: skip
    return table(["Change", "Before", "After", "Tasks gained / lost", "p"], rows)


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


FIGURE_ROWS = [
    ("LeWM teacher, 72.3 MB", "teacher"),
    ("Base int8, 287 kB (shipped)", MAIN),
    ("Base int4", "base_int4"),
    ("Base int8, no proposal network", f"{MAIN}-no-proposal"),
    ("Small int8", "small_int8"),
    ("Base int8, one plan per 25 steps", f"{MAIN}-open-loop"),
    ("Base int8, proposal network only", f"{MAIN}-proposal-only"),
    ("Small int8, no augmentation", "small_int8_expert_only"),
    ("Small int8, no teacher", "small_int8_no_teacher"),
]


def success_figure() -> None:
    """Held-out success with 95% Wilson intervals for every evaluated system."""
    rows = [(label, r) for label, name in FIGURE_ROWS if (r := result("test", name))]

    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams.update({"svg.hashsalt": "jepa", "font.size": 11, "svg.fonttype": "path"})
    import matplotlib.pyplot as plt

    ink, muted, rule, blue = "#191919", "#666666", "#dcdfe2", "#257de0"
    figure, axis = plt.subplots(figsize=(8, 0.4 * len(rows) + 1.1), layout="constrained")
    for y, (_, r) in enumerate(rows):
        low, high = (100 * v for v in r["wilson_95"])
        axis.plot([low, high], [y, y], color=blue, linewidth=2, solid_capstyle="round")
        axis.plot(100 * r["success_rate"], y, "o", color=blue, markersize=8,
                  markeredgecolor="white", markeredgewidth=1.5)  # fmt: skip
        axis.annotate(f"{100 * r['success_rate']:.0f}%", (high, y), (8, 0), color=ink,
                      textcoords="offset points", va="center")  # fmt: skip
    axis.set_yticks(range(len(rows)), [f"{label}  (n={r['n']})" for label, r in rows])
    axis.set_ylim(len(rows) - 0.5, -0.5)
    axis.set_xlim(0, 105)
    axis.set_xticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
    axis.set_title("Success on held-out demonstrations, 95% intervals",
                   loc="left", color=ink, fontsize=12)  # fmt: skip
    axis.grid(axis="x", color=rule, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(axis="x", colors=muted, length=0)
    axis.tick_params(axis="y", colors=ink, length=0)
    axis.spines[:].set_visible(False)
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES / "success.svg", facecolor="white", metadata={"Date": None})
    plt.close(figure)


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
    success_figure()
    print("README updated")
