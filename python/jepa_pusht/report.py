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


def generalization_figure() -> None:
    """Five-block prediction error on unseen demonstrations, with and without augmentation."""
    curves = []
    for label, name, color in (
        ("Recorded trajectories only", "small_int8_expert_only", "#f47230"),
        ("Plus symmetry-augmented ones", "small_int8", "#257de0"),
    ):
        path = REPO / "models" / f"{name}.json"
        if not path.exists():
            return
        rows = [r for r in json.loads(path.read_text())["dev_curve"] if r["phase"] == "float"]
        curves.append((label, color, rows))

    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams.update({"svg.hashsalt": "jepa", "font.size": 11, "svg.fonttype": "path"})
    import matplotlib.pyplot as plt

    ink, muted, rule = "#191919", "#666666", "#dcdfe2"
    figure, axis = plt.subplots(figsize=(7.2, 3.8), layout="constrained")
    top = 0.0
    for label, color, rows in curves:
        x, y = [r["step"] / 1000 for r in rows], [r["dev_dyn_5"] for r in rows]
        top = max(top, *y)
        axis.plot(x, y, color=color, linewidth=2, marker="o", markersize=5, label=label)
        axis.annotate(f"{y[-1]:.2f}", (x[-1], y[-1]), (8, 0), textcoords="offset points",
                      va="center", color=ink)  # fmt: skip
    copy = curves[0][2][0]["dev_copy_5"]
    axis.axhline(copy, color=muted, linewidth=1, linestyle=(0, (4, 3)))
    axis.annotate("Predict no change", (curves[0][2][0]["step"] / 1000, copy), (0, 5),
                  textcoords="offset points", color=muted)  # fmt: skip
    axis.set_ylim(0, 1.15 * max(top, copy))
    axis.set_xlabel("Training step (thousands)", color=muted)
    axis.set_title("Unexplained latent variance, 25 steps ahead, unseen demos",
                   loc="left", color=ink, fontsize=12)  # fmt: skip
    axis.grid(axis="y", color=rule, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(colors=muted, length=0)
    axis.spines[:].set_visible(False)
    axis.legend(frameon=False, loc="lower left", labelcolor=ink)
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES / "generalization.svg", facecolor="white", metadata={"Date": None})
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
    generalization_figure()
    print("README updated")
