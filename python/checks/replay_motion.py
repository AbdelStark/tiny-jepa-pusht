"""Re-run the two released controllers on frozen inputs, without selecting models."""

from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from jepa_pusht import motion, registry
from jepa_pusht.cli import configure_cpu
from jepa_pusht.data import Episodes, ExpertData
from jepa_pusht.evaluate import StudentPolicy, evaluate
from jepa_pusht.export import latent_scale
from jepa_pusht.format import FLAG_PROPOSAL, CemConfig, JepaFile, load, parse, serialize
from jepa_pusht.native import NativeModel
from jepa_pusht.provenance import resolve_output, resolve_root, sha256_bytes
from jepa_pusht.records import exact, require
from jepa_pusht.render import make_env, render_state, to_student


def ablate(file: JepaFile, mode: str) -> JepaFile:
    if mode == "noprior":
        header = replace(file.header, flags=file.header.flags & ~FLAG_PROPOSAL)
        return parse(
            serialize(header, {k: v for k, v in file.tensors.items() if not k.startswith("prop.")})
        )
    if mode == "motor":
        layers = dict(file.tensors)
        for key in ("pred.fc2.w", "pred.fc2.b"):
            array = file[key].copy()
            array[:94] = 0
            layers[key] = replace(layers[key], data=array)
        return parse(serialize(file.header, layers))
    return file


def response(sequence: np.ndarray) -> float:
    x = v = 0.0
    for push in sequence:
        target = x + 100.0 * push
        for _ in range(10):
            v += 0.01 * (100.0 * (target - x) - 20.0 * v)
            x += 0.01 * v
    return float(x)


def centroid(frame: np.ndarray) -> np.ndarray | None:
    rgb = frame.astype(np.float32)
    weights = np.maximum(rgb[..., 2] - rgb[..., 0] - 50, 0)
    if weights.sum() < 1:
        return None
    ax = np.arange(64, dtype=np.float32)
    return np.array([weights.sum(axis=0) @ ax, weights.sum(axis=1) @ ax]) * (8 / weights.sum())


class PixelControl(StudentPolicy):
    """Match the 25-step cadence for the straight and corrected controls."""

    kernel = np.array([response(row) for row in np.eye(25)])
    gain = response(np.ones(25))

    def _plan(self, info: dict[str, Any], i: int) -> tuple[np.ndarray, float]:
        a, b = (centroid(to_student(np.asarray(info[k][i][-1]))) for k in ("pixels", "goal"))
        if self.cem is None:
            actions = np.zeros((25, 2), np.float32)
            if a is not None and b is not None:
                actions[:] = np.clip((b - a) / self.gain, -0.8, 0.8)
            return actions, 0.0
        actions, ms = super()._plan(info, i)
        if a is not None and b is not None:
            k = self.kernel
            actions = actions.copy()
            actions += np.outer(k / (k @ k), (b - a) - k @ actions)
            actions = np.clip(actions, -1.0, 1.0)
        return actions, ms


def forecast(
    root: Path, data: ExpertData, tasks: Episodes, actions: np.ndarray, record: dict[str, Any]
) -> None:
    """Compare interventions in a shared feature basis, excluding reweighted axes."""
    at = data.offset[tasks.episode] + tasks.start
    with closing(make_env()) as env:
        rows = data.state[(at[:, None] + np.arange(6) * 5).ravel()]
        frames = np.stack([to_student(render_state(env, s)) for s in rows])
    target = None
    n = len(tasks)
    for name, path in (("v1", registry.GRAPH), ("primary", motion.GRAPH)):
        graph = load(root / path)
        mu = np.array(graph.header.action_mean_q16) / 65536.0
        sigma = np.array(graph.header.action_std_q16) / 65536.0
        raw = np.rint((actions.astype(float) - mu) / sigma * 8192).reshape(n, 50)
        q = raw.clip(-32767, 32767).astype("<i2")
        exact(int((raw != q).sum()), record["clipped"], "clipping")
        variants = dict(
            actual=q,
            permuted=np.roll(q, n // 2, axis=0),
            zero=np.tile(np.rint(-mu / sigma * 8192).astype("<i2"), (n, 25)),
            reversed=q.reshape(-1, 25, 2)[:, ::-1].reshape(n, 50),
        )
        scale = latent_scale(graph)
        with NativeModel(graph) as model:
            enc = np.stack([model.encode(x) for x in frames]).reshape(n, 6, 96)
            if target is None:
                target = enc[:, :, :94].astype(float) * scale
            predictions = {
                k: np.stack([model.rollout(z, a) for z, a in zip(enc[:, 0], paths, strict=True)])[
                    :, :, :94
                ].astype(float)
                * scale
                for k, paths in variants.items()
            }
            predictions["persistence"] = enc[:, 0:1, :94].astype(float) * scale
        var = target.var(axis=(0, 1)).mean()
        errors = {k: np.square(p - target).mean(axis=-1) / var for k, p in predictions.items()}
        expected = record["forecast"][name]
        for k, y in errors.items():
            require(
                bool(np.allclose(y.mean(0), expected["nmse"][k], atol=1e-10, rtol=0)),
                "forecast",
                "E_PARITY",
            )
        better = errors["actual"][:, -1] < errors["permuted"][:, -1]
        exact(float(better.mean()), expected["beats_permutation"], "permutation")
        print(
            tasks.name,
            name,
            "25-step normalized error",
            round(float(errors["actual"][:, -1].mean()), 4),
            flush=True,
        )


def replay(root: Path, group: str, *, controls: bool) -> None:
    configure_cpu(1)
    cv2.setNumThreads(1)
    motion.verify(root)
    doc = motion.study(root)
    record = doc[group]
    work = resolve_output(root, "work")
    data = ExpertData(resolve_output(work, "expert"))
    data.verify_records(work)
    source = np.asarray(record["pairs"], dtype=np.int64)
    tasks = Episodes(group, source[:, 0], source[:, 1])
    tasks.validate(data)
    exact(data.demo[tasks.episode].tolist(), record["demos"], "source_ids")
    exact(np.unique(record["demos"]).tolist(), data.test_demos.tolist(), "demo_split")
    if group == "stress":
        from checks.motion_tasks import stress

        data, tasks = stress(data, doc)
    at = data.offset[tasks.episode] + tasks.start
    a, b = data.state[at].astype(float), data.state[at + 25].astype(float)
    outside = (np.linalg.norm(a[:, 2:4] - b[:, 2:4], axis=1) >= 20) | (
        np.abs((a[:, 4] - b[:, 4] + np.pi) % (2 * np.pi) - np.pi) >= np.pi / 9
    )
    exact("".join(str(int(v)) for v in outside), record["need_move"], "difficulty")
    actions = data.controls if group == "stress" else data.action[at[:, None] + np.arange(25)]
    forecast(root, data, tasks, actions, record)
    names = ["primary", "v1", "direct", "proposal", "v1-proposal"]
    if controls:
        names += ["motor", "no-proposal", "v1-narrow", "corrected", "corrected-proposal"]
    for name in names:
        spec = doc["freeze"]["policies"][name]["config"]
        tag, mode, _ = spec["recipe"]
        filename = {"v1": registry.GRAPH, "stable6": motion.GRAPH}[tag]
        file = ablate(load(root / filename), mode)
        if mode != "direct":
            exact(sha256_bytes(file.raw), spec["graph"], "graph")
        cls = PixelControl if mode in ("direct", "correct") else StudentPolicy
        cem = CemConfig(**spec["cem"]) if "cem" in spec else None
        for row in record["runs"][name]:
            policy = cls(file, tasks, cem=cem, seed=row["seed"], workers=8)
            result = evaluate(policy, data, tasks)
            exact(result["outcomes"], row["outcomes"], "outcomes")
            require("".join(map(str, policy.replans)) == row["plans"], "observations", "E_PARITY")
            print(group, name, row["seed"], result["successes"], "/", len(tasks), flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--group", choices=("reserve", "stress", "both"), default="both")
    args.add_argument(
        "--controls", action="store_true", help="Include all ablations of the released graphs"
    )
    options = args.parse_args()
    for name in ("reserve", "stress") if options.group == "both" else (options.group,):
        replay(resolve_root(Path.cwd()), name, controls=options.controls)
