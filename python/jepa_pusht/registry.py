"""Join a measured graph to its training and calibration inputs without opening private arrays."""

from __future__ import annotations

import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any

from jepa_pusht import __version__, teacher
from jepa_pusht.data import SOURCES, SPLIT_DIGEST
from jepa_pusht.errors import fail
from jepa_pusht.format import JepaFile, load
from jepa_pusht.provenance import (
    COMMIT,
    Manifest,
    Ref,
    byte_ref,
    checked_ref,
    digest,
    fields,
    logical,
    read_json,
    ref,
    resolve_output,
    sha256_bytes,
    validate_manifest,
    verify_ref,
)
from jepa_pusht.records import (
    BUDGET,
    LABEL_PLAN,
    MODEL,
    RECIPE,
    STUDENT,
    TRAIN_COUNTS,
    Validation,
    check_scales,
    exact,
    hashed,
    integer,
    lookup,
    read_metrics,
    require,
    run_settings,
)

CONFIG = f"python/configs/{MODEL}.toml"
GRAPH = f"models/{MODEL}.jepa"
REGISTRY = f"models/{MODEL}.json"
RUN = f"work/runs/{MODEL}/"
SPLIT = "work/expert/split.json"
SCALER = {
    "scope": "train",
    "mean": [-0.007469667458185063, 0.00710895867491497],
    "std": [0.2095001004334794, 0.20753382311890872],
}
TRAIN_SETTINGS = {
    "config": RECIPE,
    "shards": 36,
    **TRAIN_COUNTS,
    "scaler": SCALER,
    "log_every": 500,
    "eval_every": 2000,
    "interop_threads": 1,
    "rng": "PCG64",
    "source": "cli",
}
ARCHIVE_KEYS = "index rows archive split_sha256 plan_sha256 sources teacher renderer precision storage batch producer settings_sha256"
MODEL_KEYS = "name file bytes bits student cem scaler config projection checkpoint labels scales training export dev"


def revision_bytes(root: Path, commit: str, path: str) -> bytes:
    if not COMMIT.fullmatch(commit):
        fail("E_INTEGRITY", "commit")
    result = subprocess.run(
        ["git", "-C", str(root), "cat-file", "blob", commit + ":" + logical(path)],
        capture_output=True,
        check=False,
    )
    if result.returncode:
        fail("E_INTEGRITY", "revision")
    return result.stdout


def published(root: Path, run: Manifest, name: str) -> Path:
    return resolve_output(root, f"results/runs/{run['run_id']}/{name}")


def check_lock(root: Path, run: Manifest, item: Ref) -> None:
    # Packaging changes the project's own version after a candidate has been measured.
    path = item["path"]
    original = revision_bytes(root, run["commit"], path)
    exact(item, byte_ref(original, path), "lock")
    name = {"python/uv.lock": "jepa-pusht", "rust/Cargo.lock": "jepa_pusht"}.get(path)
    if name:
        prefix = f'[[package]]\nname = "{name}"\nversion = "'
        recorded = (prefix + run["package"] + '"\n').encode()
        require(original.count(recorded) == 1, "lock_package", "E_INTEGRITY")
        original = original.replace(recorded, (prefix + __version__ + '"\n').encode())
    verify_ref(resolve_output(root, path), byte_ref(original, path))


def check_run(root: Path, run: Manifest, stage: str, precision: str) -> dict[str, Any]:
    validate_manifest(run)
    exact(
        [run["stage"], run["dirty"], run["host"]["precision"], run["host"]["deterministic"]],
        [stage, False, precision, True],
        "producer",
    )
    exact(run["settings"]["path"], f"work/settings/{run['settings']['sha256']}.json", "settings")
    for item in run["locks"]:
        check_lock(root, run, item)
    settings = run_settings(published(root, run, "settings.json"), run)
    exact(read_json(published(root, run, "manifest.json")), run, "manifest")
    return settings


def check_split(path: Path, parent: Ref) -> dict[str, Any]:
    verify_ref(path, parent)
    obj = fields(read_json(path), "groups seed split_sha256", kind="split")
    exact(
        [obj["seed"], obj["split_sha256"], digest(obj["groups"])],
        [20260313, SPLIT_DIGEST, SPLIT_DIGEST],
        "split",
    )
    return fields(obj["groups"], "train dev test")


def label_marker(training: Manifest) -> Ref:
    parents = [r for r in training["inputs"] if r["path"].startswith("work/stages/label/")]
    if len(parents) != 1:
        fail("E_INTEGRITY", "label_parent")
    parts = parents[0]["path"].split("/")
    if len(parts) != 5 or parts[4] != "manifest.json":
        fail("E_SCHEMA", "label_parent")
    hashed(parts[3], "label_id")
    return parents[0]


def check_labels(root: Path, training: Manifest, archives: list[Ref]) -> Manifest:
    marker = label_marker(training)
    key = marker["path"].split("/")[3]
    saved = resolve_output(root, f"results/runs/{key}/manifest.json")
    verify_ref(saved, marker)
    run = validate_manifest(read_json(saved))
    exact([run["run_id"], len(run["outputs"]), len(archives)], [key, 36, 36], "prefix")
    values = check_run(root, run, "label", "bf16")
    packages = run["packages"]
    renderer = ",".join(
        f"{p}={packages[p]}"
        for p in ("stable-worldmodel", "pygame", "pymunk", "opencv-python-headless")
    )
    recipe = {
        "seed": 7,
        "episodes": 256,
        "stride": 5,
        "batch": 64,
        "renderer": renderer,
        "precision": "bf16",
        "storage": "f16",
        "source": SOURCES,
        "teacher": teacher.FILES,
        "versions": {k: packages[k] for k in ("torch", "transformers", "numpy")},
        "implementation": {
            k: sha256_bytes(revision_bytes(root, run["commit"], "python/jepa_pusht/" + k))
            for k in ("labels.py", "render.py", "teacher.py")
        },
    }
    exact(values, recipe | {"shards": 36, "render_workers": 1}, "label_recipe")
    split = lookup(run["inputs"], SPLIT)
    check_split(published(root, run, "split.json"), split)
    exact(
        run["inputs"],
        sorted([*SOURCES, *teacher.FILES, split], key=lambda r: r["path"]),
        "label_inputs",
    )
    plans = []
    for i, (receipt, archive) in enumerate(zip(run["outputs"], archives, strict=True)):
        base = f"shard-{i:03d}"
        exact(receipt["path"], f"work/labels/{base}.json", "receipt")
        exact(archive["path"], f"work/labels/{base}.npz", "archive")
        path = published(root, run, base + ".json")
        verify_ref(path, receipt)
        row = fields(read_json(path), ARCHIVE_KEYS, kind="shard")
        rows = integer(row["rows"], "rows", 1)
        plan = hashed(row["plan_sha256"], "plan")
        require(rows * 12688 < archive["size"] <= rows * 12688 + 16384, "archive_size")
        expected = {
            "index": i,
            "archive": archive,
            "split_sha256": SPLIT_DIGEST,
            "sources": SOURCES,
            "teacher": teacher.FILES,
            "renderer": renderer,
            "precision": "bf16",
            "batch": 64,
            "storage": "f16",
            "producer": run["commit"],
            "settings_sha256": digest(recipe),
        }
        exact({k: row[k] for k in expected}, expected, "label_identity")
        plans.append([i, rows, plan])
    exact(digest(plans), LABEL_PLAN, "rows")
    exact(training["packages"], packages, "label_stack")
    return run


def check_training(root: Path, run: Manifest, archives: list[Ref], config: Ref) -> Validation:
    settings = check_run(root, run, "train", "f32")
    exact(settings, TRAIN_SETTINGS, "training")
    prefix = check_labels(root, run, archives)
    exact(config["path"], CONFIG, "config")
    verify_ref(resolve_output(root, CONFIG), config)
    exact(
        sha256_bytes(revision_bytes(root, run["commit"], CONFIG)), config["sha256"], "recipe_file"
    )
    parents = [
        *SOURCES,
        lookup(prefix["inputs"], SPLIT),
        config,
        label_marker(run),
        *prefix["outputs"],
        *archives,
    ]
    exact(run["inputs"], sorted(parents, key=lambda r: r["path"]), "training_inputs")
    exact(
        [r["path"] for r in run["outputs"]],
        [RUN + p for p in ("final.pt", "float.pt", "metrics.jsonl", "projection.npz")],
        "training_outputs",
    )
    require(all(0 < r["size"] <= 16 << 20 for r in run["outputs"]), "training_size")
    metrics = published(root, run, "metrics.jsonl")
    verify_ref(metrics, lookup(run["outputs"], RUN + "metrics.jsonl"))
    return read_metrics(metrics, run, settings)


def export_settings(name: str, bits: int, cem: dict[str, Any], canonical: bool) -> dict[str, Any]:
    return {
        "name": name,
        "bits": bits,
        "cem": cem,
        "scaler": "train",
        "noise_seed": 0,
        "headroom": 1.25,
        "calibration": "prefix-2-stride-2048",
        "batch": 64,
        "canonical": canonical,
    }


def export_parents(run: Manifest, marker: Ref, config: Ref, archives: list[Ref]) -> list[Ref]:
    return sorted([marker, config, *run["outputs"], *archives[:2]], key=lambda r: r["path"])


def validate_registry(root: Path, record: Any, file: JepaFile) -> dict[str, Any]:
    registry = fields(record, MODEL_KEYS, kind="model")
    exact(
        [registry[k] for k in ("name", "bits", "student", "cem", "scaler")],
        [MODEL, 8, STUDENT, BUDGET, "train"],
        "model",
    )
    h = file.header
    exact(
        [
            h.flags,
            h.cem_seed,
            asdict(h.cem),
            h.latent_dim,
            list(h.action_mean_q16),
            list(h.action_std_q16),
        ],
        [2, 42, BUDGET, 96, [-490, 466], [13730, 13601]],
        "header",
    )
    exact([file[f"enc.conv{i}.w"].shape[0] for i in range(4)], STUDENT["channels"], "channels")
    exact([file["pred.fc0.w"].shape[0], file["prop.fc0.w"].shape[0]], [192, 64], "hidden")
    model = checked_ref(registry["file"])
    exact(
        [model["path"], model["size"], model["sha256"]],
        [GRAPH, len(file.raw), sha256_bytes(file.raw)],
        "graph",
    )
    exact(registry["bytes"], file.byte_accounting(), "accounting")
    train = validate_manifest(registry["training"])
    export = validate_manifest(registry["export"])
    config = checked_ref(registry["config"])
    require(isinstance(registry["labels"], list), "labels")
    archives = [checked_ref(r) for r in registry["labels"]]
    dev = check_training(root, train, archives, config)
    exact(dev, registry["dev"], "validation")
    exact(registry["projection"], lookup(train["outputs"], RUN + "projection.npz"), "projection")
    exact(registry["checkpoint"], lookup(train["outputs"], RUN + "final.pt"), "checkpoint")
    exact(
        check_run(root, export, "export", "f32"), export_settings(MODEL, 8, BUDGET, True), "export"
    )
    exact(export["packages"], train["packages"], "export_stack")
    parent = ref(published(root, train, "manifest.json"), RUN + "manifest.json")
    exact(export["inputs"], export_parents(train, parent, config, archives), "export_inputs")
    exact(export["outputs"], [model], "export_outputs")
    check_scales(registry["scales"], file, archives[:2], canonical=True)
    for k in ("mean", "std"):
        exact(registry["scales"][k], SCALER[k], "scaler")
    return registry


def read_registry(root: Path) -> dict[str, Any]:
    file = load(resolve_output(root, GRAPH))
    return validate_registry(root, read_json(resolve_output(root, REGISTRY)), file)
