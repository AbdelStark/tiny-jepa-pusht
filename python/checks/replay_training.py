"""Recompute the last dev record from trusted persisted coordinates and final weights."""

import argparse
import json
from pathlib import Path

from jepa_pusht.cli import configure_cpu
from jepa_pusht.data import ExpertData
from jepa_pusht.provenance import (
    read_json,
    resolve_output,
    valid_name,
    validate_manifest,
    verify_ref,
)
from jepa_pusht.records import MODEL, exact, lookup, read_metrics, run_settings, work_path
from jepa_pusht.registry import TRAIN_SETTINGS
from jepa_pusht.student import load_checkpoint
from jepa_pusht.train import LabelSet, Projection, TrainConfig, scaler, validate


def check(work: Path, name: str) -> None:
    root = resolve_output(work, "runs/" + valid_name(name))
    run = validate_manifest(read_json(root / "manifest.json"))
    settings = run_settings(root / "settings.json", run)
    config = TrainConfig.from_dict(settings["config"])
    if name == MODEL:
        assert not run["dirty"]
        exact(settings, TRAIN_SETTINGS, "settings")
    configure_cpu(run["host"]["threads"])
    data = ExpertData(work / "expert")
    data.verify_records(work)
    labels = LabelSet(data, work / "labels", settings["shards"])
    exact(scaler(labels), settings["scaler"], "scaler")
    for key, count in labels.counts().items():
        exact(settings[key], count, key)
    for item in labels.receipts + labels.archives:
        exact(lookup(run["inputs"], item["path"]), item, "label")
    for item in run["outputs"]:
        verify_ref(work_path(work, item), item)
    recorded = read_metrics(root / "metrics.jsonl", run, settings)
    state, info = load_checkpoint(root / "final.pt")
    assert state.config == config.student and info["bits"] == config.bits
    projection = lookup(run["outputs"], f"work/runs/{name}/projection.npz")
    basis = Projection.load(root / "projection.npz", projection, config.student.latent_dim)
    observed = validate(state, labels, basis.targets(labels.latent))
    diffs = {k: observed[k] - v if v is not None else None for k, v in recorded.items()}
    print(
        json.dumps(
            {
                "run_id": run["run_id"],
                "explained": basis.explained,
                **labels.counts(),
                "projection": projection["sha256"],
                "observed": observed,
                "differences": diffs,
            },
            allow_nan=False,
        )
    )
    exact(observed, recorded, "replay")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, default=Path("../work"))
    parser.add_argument("--name", default=MODEL)
    args = parser.parse_args()
    check(args.work, args.name)
