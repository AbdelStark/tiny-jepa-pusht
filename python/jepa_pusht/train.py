"""Supervised distillation and folded weight training, with an isolated self-target diagnostic."""

from __future__ import annotations

import argparse
import math
import os
import random
import time
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from jepa_pusht.cli import configure_cpu
from jepa_pusht.data import SOURCES, ExpertData
from jepa_pusht.errors import ExecutionError, Invalid, fail
from jepa_pusht.labels import plan_shards, read_shard, verify_shard
from jepa_pusht.pipeline import Stage, progress
from jepa_pusht.provenance import (
    Ref,
    byte_ref,
    describe_host,
    digest,
    encode,
    fields,
    logical,
    manifest,
    new_directory,
    preflight,
    read_json,
    ref,
    resolve_output,
    sha256_file,
    sibling,
    valid_name,
    validate_manifest,
    verify_ref,
    write_bytes,
    write_json,
)
from jepa_pusht.spec import ACTION_BLOCK, ACTION_SPAN, HORIZON, TEACHER_LATENT
from jepa_pusht.student import Student, StudentConfig, load_checkpoint, save_checkpoint

LOG_EVERY = 500
EVAL_EVERY = 2000


@dataclass(frozen=True)
class TrainConfig:
    name: str
    student: StudentConfig = field(default_factory=StudentConfig)
    bits: int = 8
    target: str = "teacher"
    steps: int = 20000
    qat_steps: int = 2000
    batch_windows: int = 64
    extra_frames: int = 256
    lr: float = 2e-3
    qat_lr: float = 2e-4
    weight_decay: float = 1e-4
    seed: int = 0
    init_from: str | None = None
    sigreg_weight: float | None = None

    def __post_init__(self) -> None:
        valid_name(self.name)
        if not isinstance(self.student, StudentConfig) or self.target not in ("teacher", "self"):
            fail("E_CONFIG", "target")
        if type(self.bits) is not int or self.bits not in (4, 8):
            fail("E_CONFIG", "bits")
        for key, lower, width in (
            ("steps", 1, 32),
            ("qat_steps", 0, 32),
            ("seed", 0, 32),
            ("batch_windows", 1, 16),
            ("extra_frames", 0, 16),
        ):
            x = getattr(self, key)
            if type(x) is not int or not lower <= x < 2**width:
                fail("E_CONFIG", key)
        for key in ("lr", "qat_lr", "weight_decay"):
            v = getattr(self, key)
            if (
                type(v) is not float
                or not math.isfinite(v)
                or v < 0
                or (v == 0 and key != "weight_decay")
            ):
                fail("E_CONFIG", key)
        if self.init_from is not None and (
            Path(logical(self.init_from)).name != "float.pt"
            or not self.qat_steps
            or self.target != "teacher"
        ):
            fail("E_CONFIG", "init_from")
        if self.target == "self" and self.sigreg_weight is None:
            object.__setattr__(self, "sigreg_weight", 0.09)
        if self.sigreg_weight is not None and (
            self.target != "self"
            or type(self.sigreg_weight) is not float
            or not math.isfinite(self.sigreg_weight)
            or self.sigreg_weight <= 0
        ):
            fail("E_CONFIG", "sigreg_weight")

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> TrainConfig:
        values = values.copy()
        network = values.pop("student", {})
        if (
            not isinstance(network, dict)
            or "name" not in values
            or set(values) - set(cls.__dataclass_fields__)
        ):
            fail("E_CONFIG", "keys")
        student = StudentConfig.from_dict(StudentConfig().to_dict() | network)
        return cls(student=student, **values)

    @classmethod
    def load(cls, path: str | Path) -> TrainConfig:
        try:
            with Path(path).open("rb") as stream:
                raw = stream.read(65537)
            if len(raw) > 65536:
                fail("E_LIMIT", "config")
            return cls.from_dict(tomllib.loads(raw.decode("utf-8")))
        except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
            raise Invalid("E_CONFIG", "toml") from error

    def to_dict(self) -> dict[str, Any]:
        values = asdict(self) | {"student": self.student.to_dict()}
        if self.target == "teacher":
            del values["sigreg_weight"]
        return values


class Projection(NamedTuple):
    mean: np.ndarray
    basis: np.ndarray
    explained: float

    def check(self, dim: int) -> None:
        b = self.basis
        if (
            self.mean.shape != (TEACHER_LATENT,)
            or b.shape != (TEACHER_LATENT, dim)
            or b.dtype != np.float32
            or self.mean.dtype != np.float32
            or not np.isfinite(self.mean).all()
            or not np.isfinite(b).all()
            or not 0 < self.explained <= 1.0 + 1e-12
            or np.any(b[np.argmax(np.abs(b), axis=0), np.arange(dim)] < 0)
            or np.max(np.abs(b.astype(np.float64).T @ b - np.eye(dim))) > 1e-5
        ):
            fail("E_NUMERIC", "projection")

    def save(self, path: Path) -> str:
        self.check(self.basis.shape[1])
        with sibling(path) as tmp, tmp.open("wb") as stream:
            np.savez(stream, mean=self.mean, basis=self.basis, explained=np.float64(self.explained))
        return sha256_file(path)

    @classmethod
    def load(cls, path: Path, expected: Ref, dim: int) -> Projection:
        verify_ref(path, expected)
        if expected["size"] > 160000:
            fail("E_LIMIT", "projection")
        with np.load(path, allow_pickle=False, max_header_size=4096) as z:
            if (
                sorted(z.files) != ["basis", "explained", "mean"]
                or z["explained"].shape
                or z["explained"].dtype != np.float64
            ):
                fail("E_CHECKPOINT", "projection")
            result = cls(z["mean"], z["basis"], float(z["explained"]))
        result.check(dim)
        return result

    def targets(self, latent: np.ndarray) -> np.ndarray:
        y = (torch.from_numpy(latent) - torch.from_numpy(self.mean)) @ torch.from_numpy(self.basis)
        if not torch.isfinite(y).all():
            fail("E_NUMERIC", "target")
        return y.numpy()


class LabelSet:
    """Preflight every receipt before allocating the training frame store."""

    def __init__(self, data: ExpertData, label_dir: str | Path, max_shards: int | None = None):
        directory = Path(label_dir)
        complete = sorted(directory.glob("shard-*.json"))
        plans = plan_shards(data)
        count = len(complete) if max_shards is None else max_shards
        if (
            type(count) is not int
            or not 1 <= count <= len(complete) <= len(plans)
            or any(p.name != f"shard-{i:03d}.json" for i, p in enumerate(complete))
        ):
            fail("E_DATA", "prefix")
        if count >= 36:
            preflight(directory.parent)
        data.split_record()
        plans = plans[:count]
        self.shards = count
        producer = None
        self.receipts: list[Ref] = []
        self.archives: list[Ref] = []
        size = 0
        for i, plan in enumerate(plans):
            header = verify_shard(data, directory, i, plan, producer=producer)
            producer = header["producer"]
            size += header["rows"]
            self.receipts.append(ref(complete[i], "work/labels/" + complete[i].name))
            self.archives.append(header["archive"])
        self.producer = producer
        self.image = np.empty((size, 64, 64, 3), np.uint8)
        self.latent = np.empty((size, TEACHER_LATENT), np.float32)
        self.episode = np.empty(size, np.int64)
        self.step = np.empty(size, np.int64)
        at = 0
        for i, plan in enumerate(plans):
            verify_ref(complete[i], self.receipts[i])
            header, arrays = read_shard(data, directory, i, plan, producer=producer)
            if header["archive"] != self.archives[i]:
                fail("E_INTEGRITY", "shard")
            end = at + header["rows"]
            for key, arr in arrays.items():
                getattr(self, key)[at:end] = arr
            at = end
        episode, step = self.episode, self.step
        self.action_mean, self.action_std = data.action_stats("train")
        rows = data.offset[episode] + step
        self.block = np.zeros((size, ACTION_SPAN), np.float32)
        inside = step + ACTION_BLOCK < data.length[episode]
        window = rows[inside, None] + np.arange(ACTION_BLOCK)
        actions = (data.action[window].astype(np.float64) - self.action_mean) / self.action_std
        self.block[inside] = actions.reshape(-1, ACTION_SPAN)
        if not np.isfinite(self.block).all():
            fail("E_NUMERIC", "actions")
        self.valid = np.zeros(size, bool)
        if size > HORIZON:
            same = (episode[1:] == episode[:-1]) & (np.diff(step) == ACTION_BLOCK)
            self.valid[:-HORIZON] = np.lib.stride_tricks.sliding_window_view(same, HORIZON).all(1)
        dev = np.isin(data.demo[episode], data.dev_demos)
        train = np.isin(data.demo[episode], data.train_demos)
        if not np.all(train ^ dev):
            fail("E_DATA", "population")
        self.dev_starts = np.flatnonzero(self.valid & dev)
        self.train_starts = np.flatnonzero(self.valid & train)
        self.train_frames = np.flatnonzero(train)
        self.dev_frames = np.flatnonzero(dev)
        if not len(self.train_starts) or not len(self.dev_starts):
            fail("E_DATA", "windows")

    def counts(self) -> dict[str, int]:
        return {
            "train_frames": len(self.train_frames),
            "dev_frames": len(self.dev_frames),
            "train_windows": len(self.train_starts),
            "dev_windows": len(self.dev_starts),
        }

    def fit_projection(self, dim: int) -> Projection:
        if type(dim) is not int or not 1 <= dim <= TEACHER_LATENT or len(self.train_frames) <= dim:
            fail("E_NUMERIC", "rank")
        z = self.latent[self.train_frames].astype(np.float64)
        mean = z.mean(0)
        z -= mean
        if not np.isfinite(z).all():
            fail("E_NUMERIC", "latent")
        try:
            values, vectors = np.linalg.eigh((z.T @ z) / (len(z) - 1))
        except np.linalg.LinAlgError as error:
            raise ExecutionError("E_NUMERIC", "projection") from error
        total = values.sum()
        if total <= 0 or values[-dim] <= 0:
            fail("E_NUMERIC", "variance")
        basis = np.ascontiguousarray(vectors[:, -dim:][:, ::-1], dtype=np.float32)
        basis *= np.sign(basis[np.argmax(np.abs(basis), axis=0), np.arange(dim)])
        result = Projection(mean.astype(np.float32), basis, float(values[-dim:].sum() / total))
        result.check(dim)
        return result

    def blocks_for(self, starts: np.ndarray) -> np.ndarray:
        if (
            not isinstance(starts, np.ndarray)
            or starts.ndim != 1
            or starts.dtype != np.int64
            or not len(starts)
            or np.any(starts < 0)
            or np.any(starts >= len(self.valid))
            or not self.valid[starts].all()
        ):
            fail("E_DATA", "starts")
        return self.block[starts[:, None] + np.arange(HORIZON)]


def sigreg(z: torch.Tensor, projections: int = 512, knots: int = 17) -> torch.Tensor:
    """LeWM's sketched Epps-Pulley regularizer towards an isotropic Gaussian. z: (N, D)."""
    directions = torch.randn(z.shape[1], projections)
    directions = directions / directions.norm(dim=0)
    t = torch.linspace(0, 3, knots)
    weights = torch.full((knots,), 6 / (knots - 1))
    weights[[0, -1]] /= 2
    phi = torch.exp(-t.square() / 2)
    x = (z @ directions).unsqueeze(-1) * t
    error = (x.cos().mean(0) - phi).square() + x.sin().mean(0).square()
    return (error @ (weights * phi)).mean() * z.shape[0]


@torch.inference_mode()
def validate(
    student: Student, labels: LabelSet, target: np.ndarray | None
) -> dict[str, float | int | None]:
    """Compute one common variance over all windows and times, not a mean of batch ratios."""
    starts = labels.dev_starts[:: max(1, len(labels.dev_starts) // 1500)]
    previous = student.training
    if not len(starts):
        fail("E_DATA", "dev")
    student.eval()
    totals = {k: 0.0 for k in ("enc", "dyn_1", "dyn_3", "dyn_5", "copy_5")}
    prop = 0.0
    targets = []
    try:
        for i in range(0, len(starts), 64):
            batch = starts[i : i + 64]
            index = batch[:, None] + np.arange(HORIZON + 1)
            z = student.encode(torch.from_numpy(labels.image[index.ravel()])).view(
                len(batch), HORIZON + 1, -1
            )
            y = (z if target is None else torch.from_numpy(target[index])).double()
            targets.append(y)
            blocks = torch.from_numpy(labels.blocks_for(batch))
            rolled = student.rollout(z[:, 0], blocks).double()
            totals["enc"] += float((z.double() - y).square().sum()) / (HORIZON + 1)
            for k in (1, 3, 5):
                totals[f"dyn_{k}"] += float((rolled[:, k - 1] - y[:, k]).square().sum())
            totals["copy_5"] += float((y[:, 0] - y[:, 5]).square().sum())
            if student.prop is not None:
                out = student.propose(z[:, 0], z[:, -1])
                prop += float((out.double() - blocks.flatten(1).double()).square().sum())
        all_y = torch.cat(targets)
        scale = float((all_y - all_y.mean((0, 1))).square().mean())
        if (
            scale <= 0
            or not math.isfinite(scale)
            or not all(math.isfinite(x) for x in (*totals.values(), prop))
        ):
            fail("E_NUMERIC", "dev")
        return {
            "windows": len(starts),
            **{k: v / (scale * len(starts) * all_y.shape[-1]) for k, v in totals.items()},
            "prop": prop / (len(starts) * HORIZON * ACTION_SPAN)
            if student.prop is not None
            else None,
        }
    finally:
        student.train(previous)


def rate(base: float, s: int, steps: int) -> float:
    warmup = min(500, max(1, steps // 10))
    return base * min((s + 1) / warmup, 0.5 * (1 + math.cos(math.pi * s / steps)))


def batch_loss(
    student: Student,
    config: TrainConfig,
    labels: LabelSet,
    target: np.ndarray | None,
    rng: np.random.Generator,
) -> dict[str, torch.Tensor]:
    starts = rng.choice(labels.train_starts, config.batch_windows, replace=True)
    index = starts[:, None] + np.arange(HORIZON + 1)
    frames = index.ravel()
    if target is not None and config.extra_frames:
        frames = np.concatenate(
            [frames, rng.choice(labels.train_frames, config.extra_frames, replace=True)]
        )
    z = student.encode(torch.from_numpy(labels.image[frames]))
    window = z[: index.size].view(len(starts), HORIZON + 1, -1)
    blocks = torch.from_numpy(labels.blocks_for(starts))
    rolled = student.rollout(window[:, 0], blocks)
    parts = {}
    if target is not None:
        y = torch.from_numpy(target[frames])
        parts["enc"] = (z - y).square().mean()
        parts["dyn"] = (rolled - y[: index.size].view_as(window)[:, 1:]).square().mean()
    else:
        if config.sigreg_weight is None:
            fail("E_CONFIG", "target")
        parts["dyn"] = (rolled - window[:, 1:]).square().mean()
        parts["sigreg"] = config.sigreg_weight * sigreg(z)
    if student.prop is not None:
        proposal = student.propose(window[:, 0].detach(), window[:, -1].detach())
        parts["prop"] = 0.1 * F.smooth_l1_loss(proposal, blocks.flatten(1))
    if not torch.isfinite(z).all() or not all(torch.isfinite(v) for v in parts.values()):
        fail("E_NUMERIC", "loss")
    return parts


def _warm_start(path: Path, config: TrainConfig, labels: LabelSet, projection_hash: str) -> Student:
    run = validate_manifest(read_json(path.parent / "manifest.json"))
    settings = fields(read_json(path.parent / "settings.json"), "stage values", kind="settings")
    verify_ref(path.parent / "settings.json", run["settings"])
    values = settings["values"]
    prior = TrainConfig.from_dict(values["config"])
    for key in (
        "student",
        "target",
        "steps",
        "batch_windows",
        "extra_frames",
        "lr",
        "weight_decay",
        "seed",
    ):
        if getattr(prior, key) != getattr(config, key):
            fail("E_CHECKPOINT", key)
    if (
        prior.init_from is not None
        or settings["stage"] != "train"
        or values["scaler"] != scaler(labels)
        or any(r not in run["inputs"] for r in labels.receipts + labels.archives)
        or values["shards"] != labels.shards
    ):
        fail("E_CHECKPOINT", "parents")
    student, state = load_checkpoint(path, run=run)
    if (
        state["projection_sha256"] != projection_hash
        or state["fused"]
        or state["bits"] != 0
        or student.config != config.student
    ):
        fail("E_CHECKPOINT", "projection")
    return student


def scaler(labels: LabelSet) -> dict[str, Any]:
    return {
        "scope": "train",
        "mean": labels.action_mean.tolist(),
        "std": labels.action_std.tolist(),
    }


def _fit(
    config: TrainConfig,
    labels: LabelSet,
    out: Path,
    log_every: int,
    eval_every: int,
    run_id: str,
    warm: Path | None,
) -> Student:
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(config.seed)
    target = None
    projection_hash = digest({"target": "self"})
    if config.target == "teacher":
        projection = labels.fit_projection(config.student.latent_dim)
        projection_hash = projection.save(out / "projection.npz")
        target = projection.targets(labels.latent)
    student = (
        Student(config.student)
        if warm is None
        else _warm_start(warm, config, labels, projection_hash)
    )
    if any(v.device.type != "cpu" or v.dtype != torch.float32 for v in student.parameters()):
        fail("E_CONFIG", "precision")

    def phase(name: str, steps: int, base: float) -> None:
        groups = [
            {
                "params": [p for p in student.parameters() if (p.dim() > 1) == decay],
                "weight_decay": config.weight_decay if decay else 0.0,
            }
            for decay in (True, False)
        ]
        optimizer = torch.optim.AdamW(groups, lr=base, betas=(0.9, 0.999), eps=1e-8)
        started = time.monotonic()
        sums: dict[str, float] = {}
        count = 0
        student.train()
        for step in range(1, steps + 1):
            lr = rate(base, step - 1, steps)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            parts = batch_loss(student, config, labels, target, rng)
            loss = torch.stack(list(parts.values())).sum()
            if not torch.isfinite(loss):
                fail("E_NUMERIC", name)
            loss.backward()
            try:
                norm = torch.nn.utils.clip_grad_norm_(
                    student.parameters(), 1.0, error_if_nonfinite=True
                )
            except RuntimeError as error:
                raise ExecutionError("E_NUMERIC", name + ".gradient") from error
            optimizer.step()
            for key, v in (parts | {"grad_norm": norm}).items():
                sums[key] = sums.get(key, 0.0) + float(v.detach())
            count += 1
            evaluate = step % eval_every == 0 or step == steps
            if evaluate or step % log_every == 0:
                dev = validate(student, labels, target) if evaluate else None
                record = {
                    "schema": 1,
                    "kind": "metric" if target is not None else "self_metric",
                    "run_id": run_id,
                    "phase": name,
                    "step": step,
                    "sec": time.monotonic() - started,
                    "count": count,
                    "lr": lr,
                    "prop": None,
                    "dev": dev,
                    **{key: v / count for key, v in sums.items()},
                }
                log.write(encode(record))
                log.flush()
                progress("update", step, steps, name)
                sums.clear()
                count = 0

    with (out / "metrics.jsonl").open("xb") as log:
        if warm is None:
            phase("float", config.steps, config.lr)
            save_checkpoint(
                out / "float.pt", student, bits=0, projection_sha256=projection_hash, run_id=run_id
            )
        student.eval()
        student.fuse_batchnorm()
        student.set_bits(config.bits)
        if config.qat_steps:
            phase("qat", config.qat_steps, config.qat_lr)
        os.fsync(log.fileno())
    save_checkpoint(
        out / "final.pt",
        student,
        bits=config.bits,
        projection_sha256=projection_hash,
        run_id=run_id,
    )
    return student.eval()


def _run(
    config: TrainConfig,
    labels: LabelSet,
    dest: Path,
    log_every: int,
    eval_every: int,
    stage: Stage | None = None,
    parents: list[Ref] | None = None,
) -> tuple[Student, list[Ref]]:
    if any(type(x) is not int or x <= 0 for x in (log_every, eval_every)):
        fail("E_CONFIG", "interval")
    values = {
        "config": config.to_dict(),
        "shards": labels.shards,
        **labels.counts(),
        "scaler": scaler(labels),
        "log_every": log_every,
        "eval_every": eval_every,
        "interop_threads": torch.get_num_interop_threads(),
        "rng": "PCG64",
        "source": "cli" if stage else "library",
    }
    inputs = labels.receipts + labels.archives + (parents or [])
    warm = None
    if config.init_from is not None:
        warm = resolve_output(stage.work if stage else dest.parent, config.init_from)
        inputs.append(ref(warm, "work/" + config.init_from))
    host = describe_host("f32", torch.get_num_threads(), 1)
    prefix = f"work/runs/{config.name}/"
    settings = {"schema": 1, "kind": "settings", "stage": "train", "values": values}
    if stage is not None:
        run = stage.begin(values, inputs, host)
    else:
        run = manifest("train", byte_ref(encode(settings), prefix + "settings.json"), inputs, host)
    with new_directory(dest) as out:
        write_json(out / "settings.json", settings)
        student = _fit(config, labels, out, log_every, eval_every, run["run_id"], warm)
        outputs = sorted(
            [ref(p, prefix + p.name) for p in out.iterdir() if p.name != "settings.json"],
            key=lambda r: r["path"],
        )
        run["outputs"] = outputs
        marker = write_json(
            out / "manifest.json", validate_manifest(run), name=prefix + "manifest.json"
        )
    return student, [*outputs, marker]


def train(
    config: TrainConfig,
    labels: LabelSet,
    out_dir: str | Path,
    *,
    log_every: int = LOG_EVERY,
    eval_every: int = EVAL_EVERY,
) -> Student:
    return _run(config, labels, Path(out_dir), log_every, eval_every)[0]


def label_parent(work: Path, labels: LabelSet) -> Ref:
    for marker in sorted(resolve_output(work, "stages/label").glob("*/manifest.json")):
        run = validate_manifest(read_json(marker))
        if (
            run["stage"] == "label"
            and run["commit"] == labels.producer
            and run["outputs"][: labels.shards] == labels.receipts
        ):
            verify_ref(marker.with_name("settings.json"), run["settings"])
            return ref(marker, "work/" + marker.relative_to(work).as_posix())
    fail("E_INTEGRITY", "label_parent")


def run_stage(args: argparse.Namespace, stage: Stage) -> list[Ref]:
    config = TrainConfig.load(args.config)
    threads = min(os.cpu_count() or 1, 12)
    configure_cpu(threads)
    work = stage.work
    dest = resolve_output(work, "runs/" + config.name)
    if dest.exists():
        fail("E_BUSY", "run")
    data = ExpertData(resolve_output(work, "expert"))
    split = data.verify_records(work)[0]
    labels = LabelSet(data, resolve_output(work, "labels"), args.shards)
    path = args.config.resolve()
    if path.is_relative_to(stage.root / "python/configs"):
        name = path.relative_to(stage.root).as_posix()
    else:
        name = f"work/configs/{sha256_file(path)}.toml"
        write_bytes(resolve_output(work, name[5:]), path.read_bytes(), replace=False)
    if TrainConfig.load(path) != config:
        fail("E_INTEGRITY", "recipe")
    parents = [ref(path, name), *SOURCES, split, label_parent(work, labels)]
    return _run(config, labels, dest, LOG_EVERY, EVAL_EVERY, stage, parents)[1]
