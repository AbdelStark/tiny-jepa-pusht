"""Verify the motion student and replay the paired demonstration-level decision offline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from jepa_pusht import registry
from jepa_pusht.format import load
from jepa_pusht.metrics import bits
from jepa_pusht.provenance import (
    digest,
    encode,
    fields,
    read_json,
    ref,
    resolve_output,
    sha256_bytes,
)
from jepa_pusht.records import check_scales, exact, hashed, integer, require

MODEL = "z96_motion"
GRAPH = f"models/{MODEL}.jepa"
REGISTRY = f"models/{MODEL}.json"
GATE = f"models/{MODEL}.gate.json"
CARD = f"models/{MODEL}.md"
BENCHMARK = "results/motion/benchmark.json"
SUMMARY = "web/comparison.json"
PROTOCOL = "pusht-motion-v1"
FREEZE = "0baaccddc702233355547a41c47fdb009a5369cc0dc15ad892ef6d31a14afe02"
STUDY = "892e4f1df36886d9018f664e16cffc04882fbec7f1827f75dbcb18373a93f0cd"
RECIPE = dict(
    encoder_seed=793,
    float_steps=6000,
    qat_steps=1200,
    robust_seed=797,
    robust_steps=3200,
    head_seed=795,
    head_steps=8000,
    gain=6,
    fixed_entries=1586,
)


def read_registry(root: Path) -> dict[str, Any]:
    original = registry.read_registry(root)
    file = load(resolve_output(root, GRAPH))
    baseline = load(resolve_output(root, registry.GRAPH))
    require(file.header == baseline.header, "motion_header", "E_INTEGRITY")
    exact(file.byte_accounting(), original["bytes"], "accounting")
    obj = read_json(resolve_output(root, REGISTRY))
    scales = fields(obj, "name file base recipe trainer scales bytes", kind="motion_student")[
        "scales"
    ]
    check_scales(scales, file, original["labels"][:2], canonical=True)
    for k in ("mean", "std"):
        exact(scales[k], original["scales"][k], "scaler")
    recipe = "python/checks/adapt.py"
    exact(
        obj,
        dict(
            schema=1,
            kind="motion_student",
            name=MODEL,
            file=ref(root / GRAPH, GRAPH),
            base=ref(root / registry.REGISTRY, registry.REGISTRY),
            recipe=RECIPE,
            trainer=ref(resolve_output(root, recipe), recipe),
            scales=scales,
            bytes=file.byte_accounting(),
        ),
        "motion_registry",
    )
    return obj


def study(root: Path) -> dict[str, Any]:
    path = resolve_output(root, BENCHMARK)
    exact(ref(path, BENCHMARK)["sha256"], STUDY, "ordered_outcomes")
    obj = fields(read_json(path), "protocol freeze reserve stress", kind="motion_study")
    exact(obj["protocol"], PROTOCOL, "protocol")
    exact(sha256_bytes(encode(obj["freeze"])), FREEZE, "freeze")
    return obj


def summarize(group: dict[str, Any], policies: dict[str, Any], *, stress: bool) -> dict[str, Any]:
    n = 190 if stress else 950
    demo = np.asarray(group["demos"])
    ids, counts = np.unique(demo, return_counts=True)
    exact([len(ids), counts.tolist()], [19, [n // 19] * 19], "demonstrations")
    move = bits(group["need_move"], n)
    exact(int(move.sum()), n if stress else 620, "motion_subset")
    masks = {"all": np.ones(n, dtype=bool)}
    if not stress:
        masks.update(move=move, near=~move)
    runs = group["runs"]
    exact(sorted(runs), sorted(policies), "controllers")
    values: dict[str, NDArray[np.float64]] = {}
    results: dict[str, Any] = {}
    for name, cfg in policies.items():
        rows = [fields(r, "seed outcomes plans source_sha256") for r in runs[name]]
        seeds = [42] if stress else cfg["seeds"]
        exact([r["seed"] for r in rows], seeds, "planner_seeds")
        hits = np.stack([bits(r["outcomes"], n) for r in rows])
        for r in rows:
            hashed(r["source_sha256"], "source")
            plans = r["plans"]
            require(
                isinstance(plans, str) and len(plans) == n and not set(plans) - set("12"), "plans"
            )
            require(
                all(
                    hit == "1" or cost == "2"
                    for hit, cost in zip(r["outcomes"], plans, strict=True)
                ),
                "miss_budget",
            )
        values[name] = hits.mean(axis=0)
        results[name] = dict(
            seeds=seeds,
            plans=[n + r["plans"].count("2") for r in rows],
            strata={
                key: dict(
                    n=int(mask.sum()),
                    success_by_seed=hits[:, mask].sum(axis=1).tolist(),
                    task_mean=float(hits[:, mask].mean()),
                )
                for key, mask in masks.items()
            },
        )
    draws = np.random.default_rng(4171).integers(0, 19, size=(20000, 19))
    differences: dict[str, Any] = {}
    for name, control in values.items():
        if name == "primary":
            continue
        paired = values["primary"] - control
        contrast = differences["primary vs " + name] = {}
        for key, mask in masks.items():
            deltas = np.array([paired[mask & (demo == i)].mean() for i in ids])
            require(bool(np.isfinite(deltas).all()), "stratum", "E_EVAL")
            interval = np.percentile(deltas[draws].mean(axis=1), [2.5, 97.5])
            contrast[key] = dict(
                demo_effect=float(deltas.mean()),
                task_effect=float(paired[mask].mean()),
                better=int((deltas > 1e-10).sum()),
                worse=int((deltas < -1e-10).sum()),
                interval=interval.tolist(),
                deltas=deltas.tolist(),
            )
    return dict(
        demos=ids.tolist(),
        results=results,
        differences=differences,
        pairs_sha256=digest(group["pairs"]),
        freeze=FREEZE,
    )


def compare(root: Path) -> dict[str, Any]:
    doc = study(root)
    policies = doc["freeze"]["policies"]
    graphs = {}
    for key, name in (("primary", GRAPH), ("v1", registry.GRAPH)):
        graphs[key] = ref(resolve_output(root, name), name)["sha256"]
        exact(graphs[key], policies[key]["config"]["graph"], "frozen_graph")
    used = {
        e
        for split in ("official", "dev", "test")
        for e, _ in read_json(resolve_output(root, f"results/{split}/tasks.json"))["pairs"]
    }
    groups = {}
    forecasts = {}
    for key, n in (("reserve", 950), ("stress", 190)):
        group = fields(doc[key], "pairs demos need_move runs forecast clipped")
        pairs = group["pairs"]
        exact(len(pairs), n, "pairs")
        for e, start in pairs:
            integer(e, "episode")
            integer(start, "start", 0, 999)
            require(e not in used, "episode_reuse", "E_INTEGRITY")
            used.add(e)
        groups[key] = summarize(group, policies, stress=key == "stress")
        forecasts[key] = dict(
            n=n,
            clipped=group["clipped"],
            results={k: dict(same94=v) for k, v in group["forecast"].items()},
        )
    exact(groups["reserve"]["demos"], groups["stress"]["demos"], "source_ids")
    return dict(schema=1, kind="motion_comparison", **graphs, **groups, forecasts=forecasts)


def passes(effect: dict[str, Any]) -> bool:
    return bool(
        effect["all"]["demo_effect"] >= 0.05
        and effect["all"]["interval"][0] > 0
        and effect["move"]["demo_effect"] > 0
        and effect["move"]["task_effect"] > 0
    )


def verify(root: Path) -> dict[str, Any]:
    entry = read_registry(root)
    summary = compare(root)
    exact(read_json(resolve_output(root, SUMMARY)), summary, "motion_report")
    effect = summary["reserve"]["differences"]["primary vs v1"]
    require(passes(effect), "motion_effect", "E_GATE")
    gate = read_json(resolve_output(root, GATE))
    exact(
        gate,
        dict(
            schema=1,
            kind="motion_gate",
            protocol=PROTOCOL,
            freeze_sha256=FREEZE,
            registry=ref(root / REGISTRY, REGISTRY),
            study=ref(root / BENCHMARK, BENCHMARK),
            summary=ref(root / SUMMARY, SUMMARY),
            minimum_gain=0.05,
            bootstrap_seed=4171,
            bootstrap_draws=20000,
            positive_lower_limit=True,
            positive_motion_gain=True,
            passed=True,
        ),
        "motion_gate",
    )
    return entry
