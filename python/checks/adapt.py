"""Rebuild the fixed v1.1 student from trusted v1.0 checkpoints and logged actions."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import smooth_l1_loss

from jepa_pusht.cli import configure_cpu
from jepa_pusht.data import ExpertData
from jepa_pusht.export import DEFAULT_CEM, export_measured, latent_scale
from jepa_pusht.format import JepaFile, load
from jepa_pusht.native import NativeModel
from jepa_pusht.provenance import (
    resolve_output,
    resolve_root,
    sha256_bytes,
    write_bytes,
    write_json,
)
from jepa_pusht.records import check_scales, exact, require
from jepa_pusht.registry import GRAPH, read_registry
from jepa_pusht.spec import ACTION_ONE, rate
from jepa_pusht.student import Student, load_checkpoint
from jepa_pusht.train import LabelSet

# Check tensor identities independently of the checkpoint container's local run ID.
SOURCE = "799a2ac8f41a8e65b46b0954814a580de6863d0489e25624eb7cc07b5c0d4c91"


def source(work: Path) -> Student:
    digest = hashlib.sha256()
    for name in ("final.pt", "float.pt"):
        model, _ = load_checkpoint(resolve_output(work, "runs/z96_int8/" + name))
        for key, tensor in sorted(model.state_dict().items()):
            digest.update(key.encode())
            digest.update(tensor.numpy().tobytes())
    exact(digest.hexdigest(), SOURCE, "source_tensors")
    model.requires_grad_(False)
    for part in (model.convs, model.norms, model.fc):
        part.requires_grad_(True)
    with torch.no_grad():
        model.fc.weight[-2:].zero_()
        model.fc.bias[-2:].zero_()
    return model


def targets(
    data: ExpertData, labels: LabelSet, graph: JepaFile
) -> tuple[torch.Tensor, torch.Tensor]:
    starts = labels.train_starts
    exact([len(starts), len(labels.image)], [172428, 230545], "windows")
    require(
        bool(np.isin(data.demo[labels.episode[starts]], data.train_demos).all()), "train", "E_DATA"
    )
    with NativeModel(graph) as model, ThreadPoolExecutor(8) as pool:

        def encode_block(i: int) -> np.ndarray:
            return np.stack([model.encode(x)[:94] for x in labels.image[i : i + 128]])

        visual = np.concatenate(list(pool.map(encode_block, range(0, len(labels.image), 128))))
    anchors = torch.from_numpy(visual.astype(np.float32) * latent_scale(graph))
    first = data.offset[labels.episode[starts]] + labels.step[starts]
    windows = first[:, None] + np.arange(25)
    command = torch.zeros(len(anchors), 2)
    command[starts] = torch.from_numpy(
        data.action[windows].sum(axis=1, dtype=np.float64).astype(np.float32)
    )
    require(bool(torch.isfinite(command).all()), "commands", "E_NUMERIC")
    return anchors, command


def fit(model: Student, loss: Callable[[], torch.Tensor], steps: int, lr: float) -> None:
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0001)
    for i in range(steps):
        optimizer.zero_grad(set_to_none=True)
        for group in optimizer.param_groups:
            group["lr"] = rate(lr, i, steps)
        value = loss()
        require(bool(torch.isfinite(value)), "loss", "E_NUMERIC")
        value.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        if (i + 1) % 1000 == 0 or i + 1 == steps:
            print(f"{i + 1}/{steps}   loss {value.detach().item():.6f}", flush=True)


def learn_motion(
    model: Student, labels: LabelSet, anchors: torch.Tensor, command: torch.Tensor
) -> None:
    configure_cpu(10)
    torch.manual_seed(793)
    rng = np.random.default_rng(793)

    def loss(robust: bool = False) -> torch.Tensor:
        idx = rng.choice(labels.train_starts, 128)
        # One row spans five controls. Five rows give the 25-step endpoint.
        loc = np.stack([idx, idx + 5], axis=1).reshape(-1)
        z = model.encode(torch.from_numpy(labels.image[loc]))
        delta = z[1::2, -2:] - z[::2, -2:]
        motion = (
            smooth_l1_loss(delta, command[idx], beta=0.1)
            if robust
            else (delta - command[idx]).square().mean()
        )
        visual = (z[:, :94] - anchors[loc]).square().mean()
        center = z[:, -2:].mean(0).square().mean()
        return motion + (0.25 if robust else 0.35) * visual + 0.001 * center

    fit(model, loss, 6000, 0.0012)
    model.fuse_batchnorm()
    model.set_bits(8)
    fit(model, loss, 1200, 0.00018)
    configure_cpu(9)
    torch.manual_seed(797)
    rng = np.random.default_rng(797)
    fit(model, lambda: loss(True), 3200, 0.00022)


@torch.no_grad()
def reserve(model: Student, mean: np.ndarray, std: np.ndarray) -> None:
    """Set the fixed rows. Each axis uses ReLU(x) - ReLU(-x) for five controls."""
    first, second, output = model.pred
    for layer, count in zip(model.pred, (4, 4, 2), strict=True):
        layer.weight[-count:].zero_()
        layer.bias[-count:].zero_()
    for j in range(4):
        axis, sign = j // 2, 1 if j % 2 == 0 else -1
        first.weight[-4 + j, 96 + axis :: 2] = float(std[axis]) * sign
        first.bias[-4 + j] = 5 * float(mean[axis]) * sign
        second.weight[-4 + j, -4 + j] = 1.0
        output.weight[-2 + axis, -4 + j] = sign


@torch.no_grad()
def reweight(model: Student, gain: int) -> None:
    model.fc.weight[-2:] *= gain
    model.fc.bias[-2:] *= gain
    model.pred[0].weight[:, 94:96] /= gain
    model.pred[2].weight[-2:] *= gain
    model.prop[0].weight[:, 94:96] /= gain
    model.prop[0].weight[:, 190:192] /= gain


def learn_heads(model: Student, labels: LabelSet) -> None:
    with torch.no_grad():
        z = torch.cat(
            [
                model.encode(torch.from_numpy(labels.image[i : i + 256]))
                for i in range(0, len(labels.image), 256)
            ]
        )
        model.pred[0].weight[:, 94:96].zero_()
        model.prop[0].weight[:, 94:96].zero_()
        model.prop[0].weight[:, 190:192].zero_()
    require(bool(torch.isfinite(z).all()), "encoder", "E_NUMERIC")
    configure_cpu(1)
    torch.manual_seed(795)
    rng = np.random.default_rng(795)
    q = np.rint(labels.block.astype(np.float64) * ACTION_ONE).clip(-32767, 32767)
    controls = torch.from_numpy(q.astype(np.float32) / ACTION_ONE)
    model.requires_grad_(False)
    model.pred.requires_grad_(True)
    model.prop.requires_grad_(True)

    def loss() -> torch.Tensor:
        reserve(model, labels.action_mean, labels.action_std)
        rows = rng.choice(labels.train_starts, 256)[:, None] + np.arange(6)
        a, b = z[rows], controls[rows[:, :-1]]
        predicted = model.rollout(a[:, 0], b)
        proposal = model.propose(a[:, 0], a[:, -1])
        return (predicted[:, :, :94] - a[:, 1:, :94]).square().mean() + 0.1 * smooth_l1_loss(
            proposal, b.flatten(1)
        )

    fit(model, loss, 8000, 0.001)
    reserve(model, labels.action_mean, labels.action_std)
    reweight(model, 6)


def rebuild(root: Path) -> None:
    configure_cpu(1)
    work = resolve_output(root, "work")
    data = ExpertData(resolve_output(work, "expert"))
    data.verify_records(work)
    original = read_registry(root)
    model = source(work)
    directory = resolve_output(work, "labels")
    labels = LabelSet(data, directory, 36)
    exact(labels.archives, original["labels"], "archives")
    print("Encoding frozen visual targets", flush=True)
    learn_motion(model, labels, *targets(data, labels, load(root / GRAPH)))
    learn_heads(model, labels)
    calibration = LabelSet(data, directory, 2)
    file, scales = export_measured(model, calibration, 8, DEFAULT_CEM)
    check_scales(scales, file, calibration.archives, canonical=True)
    path = resolve_output(root, "build/motion/z96_motion.jepa")
    write_bytes(path, file.raw, replace=False)
    write_json(path.with_suffix(".scales.json"), scales, replace=False)
    print(sha256_bytes(file.raw))
    require(
        file.raw == resolve_output(root, "models/z96_motion.jepa").read_bytes(),
        "motion_graph",
        "E_PARITY",
    )


if __name__ == "__main__":
    rebuild(resolve_root(Path.cwd()))
