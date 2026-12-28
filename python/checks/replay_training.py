"""Recompute the last dev record from trusted persisted coordinates and final weights."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from jepa_pusht.cli import configure_cpu
from jepa_pusht.data import ExpertData
from jepa_pusht.export import export_measured
from jepa_pusht.format import CemConfig, JepaFile
from jepa_pusht.integer import IntegerModel
from jepa_pusht.native import NativeModel
from jepa_pusht.provenance import (
    byte_ref,
    read_json,
    resolve_output,
    resolve_root,
    valid_name,
    validate_manifest,
    verify_ref,
)
from jepa_pusht.records import BUDGET, MODEL, exact, lookup, read_metrics, run_settings, work_path
from jepa_pusht.registry import GRAPH, TRAIN_SETTINGS, read_registry
from jepa_pusht.spec import ACTION_LIMIT, ACTION_ONE, HORIZON, PLAN_LEN
from jepa_pusht.student import Student, load_checkpoint
from jepa_pusht.train import LabelSet, Projection, TrainConfig, scaler, validate


@torch.inference_mode()
def compare_graph(
    labels: LabelSet, student: Student, graph: JepaFile, scale: float
) -> dict[str, float]:
    """Compare equal actions and both endpoints at the validation starts. No fitting."""
    starts = labels.dev_starts[:: max(1, len(labels.dev_starts) // 1500)]
    ref = IntegerModel(graph)
    sums: dict[str, np.ndarray] = {}

    def observe(name: str, actual: np.ndarray, expected: torch.Tensor) -> None:
        target = expected.double().numpy()
        assert actual.shape == target.shape
        sums.setdefault(name, np.zeros(2))
        sums[name] += [np.square(actual - target).sum(), np.square(target).sum()]

    with NativeModel(graph) as native:
        for i in range(0, len(starts), 64):
            batch = starts[i : i + 64]
            n = len(batch)
            images = labels.image[np.concatenate((batch, batch + HORIZON))]
            q = np.stack([native.encode(image) for image in images])
            for image, value in zip(images, q, strict=True):
                np.testing.assert_array_equal(value, ref.encode(image))
            z = student.encode(torch.from_numpy(images))
            observe("encoder", q * scale, z)
            blocks = np.rint(labels.blocks_for(batch) * ACTION_ONE).clip(
                -ACTION_LIMIT, ACTION_LIMIT
            )
            expected = student.rollout(z[:n], torch.from_numpy(blocks / ACTION_ONE))
            plans = blocks.astype(np.int16).reshape(n, PLAN_LEN)
            states = np.stack([native.rollout(a, b) for a, b in zip(q[:n], plans, strict=True)])
            for a, b, steps in zip(q[:n], plans, states, strict=True):
                np.testing.assert_array_equal(steps, ref.rollout(a, b[None])[0])
            observe("rollout", states[:, 1:] * scale, expected)
            observe("last_step", states[:, -1] * scale, expected[:, -1])
            proposed = np.stack([ref.propose(a, b) for a, b in zip(q[:n], q[n:], strict=True)])
            observe("proposal", proposed / ACTION_ONE, student.propose(z[:n], z[n:]).clamp(-4, 4))

    result = {}
    for key, (error, energy) in sums.items():
        assert np.isfinite([error, energy]).all() and (energy > 0 or error == 0)
        result[key] = float(np.sqrt(error / energy)) if energy else 0.0
    return result


def check(work: Path, name: str, *, export: bool = False) -> None:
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
    extra = {}
    if export:
        registry = read_registry(resolve_root(Path.cwd()))
        exact(registry["training"], run, "training")
        calibration = LabelSet(data, work / "labels", 2)
        graph, scales = export_measured(state, calibration, config.bits, CemConfig(**BUDGET))
        exact(byte_ref(graph.raw, GRAPH), registry["file"], "graph")
        exact(scales, registry["scales"], "scales")
        extra["graph"] = registry["file"]
        extra["relative_rms"] = compare_graph(labels, state, graph, scales["latent_scale"])
    print(
        json.dumps(
            {
                "run_id": run["run_id"],
                "explained": basis.explained,
                **labels.counts(),
                "projection": projection["sha256"],
                "observed": observed,
                "differences": diffs,
                **extra,
            },
            allow_nan=False,
        )
    )
    exact(observed, recorded, "replay")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, default=Path("../work"))
    parser.add_argument("--name", default=MODEL)
    parser.add_argument(
        "--export", action="store_true", help="Rebuild and compare the registered graph"
    )
    args = parser.parse_args()
    check(args.work, args.name, export=args.export)
