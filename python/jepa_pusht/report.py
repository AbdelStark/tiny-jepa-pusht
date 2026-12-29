"""Build a deterministic human-readable view of validated outcomes."""

from __future__ import annotations

import argparse
from decimal import ROUND_HALF_EVEN, Decimal
from io import BytesIO
from pathlib import Path

from jepa_pusht import motion
from jepa_pusht.errors import fail
from jepa_pusht.gate import Decision, Rows, compare, evidence_refs, verified_evidence
from jepa_pusht.metrics import ResultRecord
from jepa_pusht.pipeline import Stage
from jepa_pusht.provenance import (
    Ref,
    byte_ref,
    describe_host,
    ref,
    resolve_output,
    resolve_root,
    write_bytes,
)
from jepa_pusht.records import MODEL, PROTOCOL, lookup
from jepa_pusht.results import RUNTIME, SELECTIONS
from jepa_pusht.spec import TEACHER_BYTES

START = "<!-- measurements:start -->"
END = "<!-- measurements:end -->"
SVG = "docs/results/size-success.svg"
BYTES = {"teacher": TEACHER_BYTES, "no-op": 0, MODEL: 182384}


def _decimal(value: float, factor: int = 1) -> str:
    return str((Decimal(str(value)) * factor).quantize(Decimal("0.1"), rounding=ROUND_HALF_EVEN))


def _time(row: ResultRecord) -> str:
    plans = row["plans"]
    if plans is None:
        return "N/A"
    return f"{_decimal(plans['p50_ms'])} per {plans['unit']}"


def table(decision: Decision, rows: Rows) -> str:
    status = "passed" if decision["passed"] else "failed"
    lines = [
        f"Scientific gate **{status}** for `{PROTOCOL}`. The [policy](models/gate.json) fixes the test criterion.",
        "",
        "| Set | System | Solved | Rate | Wilson 95% | Demos | File bytes | Native bytes | Median ms |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for group, system in SELECTIONS:
        row = rows[group, system]
        lo, hi = row["wilson_95"]
        size = BYTES[system]
        native = (
            str(lookup(row["manifest"]["inputs"], RUNTIME)["size"]) if system == MODEL else "N/A"
        )
        lines.append(
            f"| {group} | [{system}](results/{group}/{system}.json) | {row['successes']}/{row['n']} "
            f"| {_decimal(row['success_rate'], 100)}% | {_decimal(lo, 100)}% to {_decimal(hi, 100)}% "
            f"| {len(row['by_demo'])} | {size or 'N/A'} | {native} | {_time(row)} |"
        )
    lines.extend(
        [
            "",
            "| Paired set | Control | Student only | Control only | Exact McNemar p |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )
    for (group, system), counts in compare(rows).items():
        lines.append(
            f"| [{group}](results/{group}/tasks.json) | {system} | {counts['only_a']} | {counts['only_b']} | {counts['p_exact']:.6g} |"
        )
    dev = rows["dev", MODEL]
    teacher = rows["official", "teacher"]
    lines.extend(
        [
            "",
            f"- [Student SHA-256 `{dev['model_sha256']}`](models/{MODEL}.json)",
            f"- [Native SHA-256 `{dev['runtime_sha256']}`](results/dev/{MODEL}.json)",
            f"- [Teacher SHA-256 `{teacher['model_sha256']}`](results/official/teacher.json)",
            "",
            "The student file and teacher checkpoint use different formats. The native size excludes the host. "
            "Teacher solve batches vary in size. Student timings measure individual plans.",
            "",
            "Images use rendered states. Training demonstrations overlap 44 of 50 official tasks. "
            "The 500 test tasks share 19 demonstrations, including states already shown in the demo. "
            "Intervals and paired counts describe these tasks. They do not establish population-level superiority.",
            "",
            f"![File sizes and task success fractions for the rows in the table]({SVG})",
        ]
    )
    return "\n".join(lines)


def figure(rows: Rows) -> bytes:
    from matplotlib import rc_context, rcParamsDefault
    from matplotlib.backends.backend_svg import FigureCanvasSVG
    from matplotlib.figure import Figure

    colors = {"no-op": "#565d63", MODEL: "#005d83", "teacher": "#a54b04"}
    with rc_context(
        {
            **rcParamsDefault,
            "svg.hashsalt": PROTOCOL,
            "svg.fonttype": "path",
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    ):
        fig = Figure(figsize=(10.2, 3.8))
        canvas = FigureCanvasSVG(fig)
        fig.subplots_adjust(left=0.085, right=0.97, bottom=0.22, top=0.75, wspace=0.25)
        for i, group in enumerate(("dev", "official", "test"), 1):
            ax = fig.add_subplot(1, 3, i)
            ax.set_title(
                {"dev": "Development", "official": "Comparison", "test": "Held-out"}[group]
            )
            ax.set_xscale("symlog", linthresh=100000)
            ax.set_xlim(-40000, 230000000)
            ax.set_xticks([0, 182384, TEACHER_BYTES], ["0", "182,384", "72,290,721"])
            ax.set_ylim(-0.04, 1.04)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
            ax.grid(axis="y", color="#dce1e4", linewidth=0.7)
            if i == 1:
                ax.set_ylabel("Task success fraction")
            for system, color in colors.items():
                if (group, system) not in rows:
                    continue
                row = rows[group, system]
                p = row["successes"] / row["n"]
                low, high = row["wilson_95"]
                ax.errorbar(
                    BYTES[system],
                    p,
                    [[max(0.0, p - low)], [max(0.0, high - p)]],
                    fmt="o",
                    capsize=3,
                    color=color,
                    label=system if i == 2 else None,
                )
        fig.legend(loc="upper center", ncol=3, frameon=False)
        fig.text(
            0.5,
            0.045,
            "File bytes (linear to 100,000 then logarithmic)   ·   Whiskers show Wilson 95% intervals",
            ha="center",
        )
        buf = BytesIO()
        canvas.print_svg(  # type: ignore[no-untyped-call]
            buf,
            metadata={
                "Date": None,
                "Creator": None,
                "Title": "Push-T file sizes and task outcomes",
            },
        )
        fig.clear()
        return b"\n".join(line.rstrip() for line in buf.getvalue().split(b"\n"))


MOTION_START = "<!-- motion:start -->"
MOTION_END = "<!-- motion:end -->"
CONTROLLERS = {
    "primary": "v1.1",
    "v1": "v1.0",
    "proposal": "v1.1 proposal only",
    "motor": "v1.1 motor dynamics only",
    "direct": "Straight pusher",
    "no-proposal": "v1.1 without proposal",
    "v1-proposal": "v1.0 proposal only",
    "v1-narrow": "v1.0 narrow search",
    "corrected": "v1.0 narrow search + correction",
    "corrected-proposal": "v1.0 proposal + correction",
    "mixed": "Mixed predictor",
    "mixed-corrected": "Mixed predictor + correction",
}


def motion_table(root: Path, *, full: bool) -> str:
    """Render the checked matched comparison separately from the v1.0 report."""
    report = motion.compare(root)
    reserve = report["reserve"]
    delta = reserve["differences"]["primary vs v1"]["all"]
    lo, hi = delta["interval"]
    lines = (
        []
        if full
        else [
            f"**+{delta['demo_effect'] * 100:.1f} percentage points** for v1.1 over v1.0 "
            f"(95% paired interval **+{lo * 100:.1f} to +{hi * 100:.1f}**).",
            "",
        ]
    )
    lines.extend(
        [
            "| Controller | Hits out of 950 by seed | Mean success | T must move (620) | Generated pushes (190) |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for key, name in CONTROLLERS.items():
        if not full and key not in ("primary", "v1", "proposal", "motor", "direct"):
            continue
        if key in ("primary", "v1"):
            path = motion.GRAPH if key == "primary" else "models/z96_int8.jepa"
            name = f"[{name}]({Path(path).name if full else path})"
        result = reserve["results"][key]["strata"]
        counts = " / ".join(map(str, result["all"]["success_by_seed"]))
        hits = report["stress"]["results"][key]["strata"]["all"]["success_by_seed"][0]
        lines.append(
            f"| {name} | {counts} | {result['all']['task_mean']:.1%} | "
            f"{result['move']['task_mean']:.1%} | {hits}/190 |"
        )
    if not full:
        lines.extend(
            [
                "",
                "The 620 movement tasks are a subset of the 950 episodes from 19 demonstrations. "
                "Planner seeds are 42, 43 and 44 in order. Deterministic controls run once. "
                "The generated pushes use different episodes and seed 42 only.",
            ]
        )
    return "\n".join(lines)


def insert_motion(root: Path, source: str, *, full: bool) -> str:
    start, end = MOTION_START, MOTION_END
    if (
        source.count(start) != 1
        or source.count(end) != 1
        or source.index(end) < source.index(start)
        or (not full and source.index(end) > source.index(START))
    ):
        fail("E_GATE", "motion_markers")
    return (
        source.partition(start)[0]
        + start
        + "\n\n"
        + motion_table(root, full=full)
        + "\n\n"
        + end
        + source.partition(end)[2]
    )


def render(root: Path, *, check: bool) -> list[Ref]:
    target = resolve_output(root, "README.md")
    image = resolve_output(root, SVG)
    source = target.read_text(encoding="utf-8")
    if (
        source.count(START) != 1
        or source.count(END) != 1
        or source.index(END) < source.index(START)
    ):
        fail("E_GATE", "markers")
    decision, rows = verified_evidence(root, promote=False)
    readme = (
        source.partition(START)[0]
        + START
        + "\n\n"
        + table(decision, rows)
        + "\n\n"
        + END
        + source.partition(END)[2]
    )
    items = [(image, figure(rows), SVG)]
    if (root / motion.GATE).exists():
        motion.verify(root)
        card = resolve_output(root, motion.CARD)
        readme = insert_motion(root, readme, full=False)
        text = insert_motion(root, card.read_text(encoding="utf-8"), full=True)
        items.append((card, text.encode(), motion.CARD))
    items.append((target, readme.encode(), "README.md"))
    for path, raw, _name in items:
        if check:
            if not path.is_file() or path.read_bytes() != raw:
                fail("E_GATE", path.name)
        else:
            write_bytes(path, raw)
    return [byte_ref(raw, name) for _, raw, name in items]


def update_readme(*, check: bool) -> None:
    render(resolve_root(Path.cwd()), check=check)


def run_stage(args: argparse.Namespace, stage: Stage) -> list[Ref]:
    parents = evidence_refs(stage.root)
    if (stage.root / motion.GATE).exists():
        parents.extend(
            ref(resolve_output(stage.root, name), name)
            for name in (motion.REGISTRY, motion.GATE, motion.BENCHMARK, motion.SUMMARY)
        )
    stage.begin(
        {"check": args.check},
        parents,
        describe_host("integer", 1, 1),
        readonly=args.check,
    )
    return render(stage.root, check=args.check)
