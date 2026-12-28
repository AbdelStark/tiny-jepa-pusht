"""Disposable synthetic corpus. The production pins reject every generated population."""

from __future__ import annotations

import io
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from jepa_pusht import labels, records, registry, results, teacher
from jepa_pusht.data import SOURCES
from jepa_pusht.export import export_measured
from jepa_pusht.format import CemConfig
from jepa_pusht.metrics import bits, by_demo, summarize, timings
from jepa_pusht.pipeline import Stage
from jepa_pusht.provenance import (
    LOCKS,
    byte_ref,
    describe_host,
    digest,
    encode,
    ref,
    write_bytes,
    write_json,
)
from jepa_pusht.records import BUDGET, MODEL, PROTOCOL, STUDENT
from jepa_pusht.registry import (
    CONFIG,
    GRAPH,
    REGISTRY,
    RUN,
    SCALER,
    SPLIT,
    TRAIN_SETTINGS,
    export_parents,
    export_settings,
    published,
)
from jepa_pusht.results import GATE, RUNTIME, SELECTIONS, eval_settings, gate_policy, policy_record
from jepa_pusht.spec import TASK_COUNTS, rate
from jepa_pusht.student import StudentConfig
from tests.conftest import random_images, random_student

PROJECT = Path(__file__).resolve().parents[2]


def git(root, *args):
    return subprocess.check_output(
        [
            "git",
            "-C",
            str(root),
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        text=True,
    ).strip()


def begin(root, stage, settings, parents, precision, workers=1):
    job = Stage(root, root / "work", stage, io.StringIO())
    job.begin(settings, parents, describe_host(precision, 1, workers))
    assert not job.run["dirty"]
    return job


def commit(stage, outputs):
    run = stage.commit(outputs)
    stage.publish_receipt()
    return ref(
        published(stage.root, run, "manifest.json"),
        f"work/stages/{stage.name}/{stage.run_id}/manifest.json",
    )


def write_fixture_graph(root, monkeypatch, simulated_data):
    split_data = simulated_data.split_record()
    for module in (registry, results):
        monkeypatch.setattr(module, "SPLIT_DIGEST", split_data["split_sha256"])
    split = byte_ref(encode(split_data), SPLIT)
    lab = begin(
        root,
        "label",
        {**labels.settings(), "shards": 36, "render_workers": 1},
        [*SOURCES, *teacher.FILES, split],
        "bf16",
    )
    write_json(published(root, lab.run, "split.json"), split_data)
    archives, receipts, plans = [], [], []
    for i in range(36):
        name = f"shard-{i:03d}"
        archive = byte_ref(bytes(12688) + bytes([i]), f"work/labels/{name}.npz")
        archives.append(archive)
        row = labels.receipt(
            simulated_data, i, archive, lab.run["commit"], np.array([i]), np.array([0])
        )
        plans.append([i, 1, row["plan_sha256"]])
        receipts.append(
            write_json(
                published(root, lab.run, name + ".json"), row, name=f"work/labels/{name}.json"
            )
        )
    monkeypatch.setattr(registry, "LABEL_PLAN", digest(plans))
    marker = commit(lab, receipts)
    config = ref(root / CONFIG, CONFIG)
    train = begin(
        root,
        "train",
        TRAIN_SETTINGS,
        [*SOURCES, split, config, marker, *receipts, *archives],
        "f32",
    )
    metrics = []
    validation = {
        "windows": len(range(0, 12037, 8)),
        "enc": 0.5,
        "dyn_1": 0.4,
        "dyn_3": 0.6,
        "dyn_5": 0.9,
        "copy_5": 0.8,
        "prop": 0.3,
    }
    for phase, steps, base in (("float", 16000, 0.002), ("qat", 1500, 0.0002)):
        for step in range(500, steps + 1, 500):
            metrics.append(
                encode(
                    {
                        "schema": 1,
                        "kind": "metric",
                        "phase": phase,
                        "step": step,
                        "sec": float(step),
                        "count": 500,
                        "enc": 0.3,
                        "dyn": 0.6,
                        "prop": 0.3,
                        "grad_norm": 1.0,
                        "lr": rate(base, step - 1, steps),
                        "dev": validation if step % 2000 == 0 or step == steps else None,
                        "run_id": train.run_id,
                    }
                )
            )
    log = published(root, train.run, "metrics.jsonl")
    write_bytes(log, b"".join(metrics))
    params = [
        byte_ref(name.encode(), RUN + name) for name in ("final.pt", "float.pt", "projection.npz")
    ]
    commit(train, [*params, ref(log, RUN + "metrics.jsonl")])
    marker = ref(published(root, train.run, "manifest.json"), RUN + "manifest.json")
    export = begin(
        root,
        "export",
        export_settings(MODEL, 8, BUDGET, True),
        export_parents(train.run, marker, config, archives),
        "f32",
    )
    inputs = SimpleNamespace(
        train_starts=np.arange(8),
        episode=np.arange(8),
        step=np.zeros(8, np.int64),
        image=random_images(8),
        blocks_for=lambda at: np.zeros((len(at), 5, 10), np.float32),
        action_mean=np.array(SCALER["mean"]),
        action_std=np.array(SCALER["std"]),
        archives=archives[:2],
    )
    file, scales = export_measured(
        random_student(config=StudentConfig()), inputs, 8, CemConfig(**BUDGET)
    )
    monkeypatch.setattr(records, "CALIBRATION_PAIRS", scales["pairs_sha256"])
    # Simulate the full calibration denominators using the same eight windows 256 times.
    scales["windows"] *= 256
    for layer in scales["layers"].values():
        for key in ("clipped", "values"):
            layer[key] *= 256
    write_bytes(root / GRAPH, file.raw)
    model = ref(root / GRAPH, GRAPH)
    commit(export, [model])
    write_json(
        root / REGISTRY,
        dict(
            schema=1,
            kind="model",
            name=MODEL,
            file=model,
            bytes=file.byte_accounting(),
            bits=8,
            student=STUDENT,
            cem=BUDGET,
            scaler="train",
            config=config,
            projection=params[2],
            checkpoint=params[0],
            labels=archives,
            scales=scales,
            training=train.run,
            export=export.run,
            dev=validation,
        ),
    )
    return split_data, split, model


def outcomes(row, ids, k):
    n = row["n"]
    text = "1" * k + "0" * (n - k)
    values = bits(text, n)
    row.update(outcomes=text, by_demo=by_demo(ids, values), **summarize(values))
    return row


def build(root, monkeypatch, simulated_data):
    for name in (
        *LOCKS,
        CONFIG,
        "Makefile",
        "python/pyproject.toml",
        "rust/Cargo.toml",
        "python/jepa_pusht/teacher.py",
        "python/jepa_pusht/labels.py",
        "python/jepa_pusht/render.py",
    ):
        (root / name).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(PROJECT / name, root / name)
    (root / ".gitignore").write_text("work/\nmodels/\nresults/\n")
    (root / "README.md").write_text(
        "Fixture\n<!-- measurements:start -->\n<!-- measurements:end -->\nFooter\n"
    )
    git(root, "init", "-q")
    git(root, "add", ".")
    git(root, "commit", "-qm", "Synthetic inputs")
    split_data, split, model = write_fixture_graph(root, monkeypatch, simulated_data)
    runtime = byte_ref(b"fixture", RUNTIME)
    freeze = None
    for group, n in TASK_COUNTS.items():
        monkeypatch.setitem(results.TASK_DIGESTS, group, digest([[i, 0] for i in range(n)]))
    for group, system in SELECTIONS:
        n = TASK_COUNTS[group]
        pairs = [[i, 0] for i in range(n)]
        ids = [i % {"test": 19, "official": 32, "dev": 9}[group] for i in range(n)]
        order = digest(pairs)
        monkeypatch.setitem(results.DEMO_DIGESTS, group, digest(ids))
        if group != "dev" and not freeze:
            write_json(root / GATE, gate_policy(model["sha256"]))
            git(root, "add", "-f", "models", "results")
            git(root, "commit", "-qm", "Freeze synthetic example")
            freeze = git(root, "rev-parse", "HEAD")
        parents = [*SOURCES, split] + ([ref(root / GATE, GATE)] if freeze else [])
        policy = policy_record(system)
        plans = None
        model_sha = runtime_sha = None
        if system == MODEL:
            parents.extend([runtime, model, ref(root / REGISTRY, REGISTRY)])
            model_sha, runtime_sha = model["sha256"], runtime["sha256"]
            plans = timings("plan", [1] * (2 * n), [0.25] * (2 * n))
        if system == "teacher":
            parents.extend(teacher.FILES)
            model_sha = teacher.WEIGHTS_SHA256
            plans = timings("batch", [n, n], [2.0, 4.0])
        stage = begin(
            root,
            "eval",
            eval_settings(group, system, n, order, policy, freeze, None),
            parents,
            "bf16" if system == "teacher" else "integer",
            policy["workers"],
        )
        dest = f"results/{group}"
        tasks = dict(
            schema=1,
            kind="tasks",
            name=group + "-seed42",
            sample_seed=42,
            goal_offset=25,
            pairs=pairs,
            pairs_sha256=order,
            split_sha256=results.SPLIT_DIGEST,
        )
        demos = dict(schema=1, kind="demos", ids=ids, pairs_sha256=order)
        write_json(published(root, stage.run, "split.json"), split_data)
        commit(
            stage,
            [
                write_json(root / dest / (name + ".json"), item, name=f"{dest}/{name}.json")
                for name, item in (("tasks", tasks), ("demos", demos))
            ],
        )
        row = dict(
            schema=1,
            kind="result",
            protocol=PROTOCOL,
            system=system,
            tasks=group,
            n=n,
            plans=plans,
            manifest=stage.run,
            model_sha256=model_sha,
            runtime_sha256=runtime_sha,
            policy=policy,
            pairs_sha256=order,
            split_sha256=results.SPLIT_DIGEST,
            wall_seconds=1.0,
        )
        write_json(
            root / dest / (system + ".json"),
            outcomes(row, ids, {"teacher": 35, MODEL: 29, "no-op": 3}[system]),
        )
    return root
