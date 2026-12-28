"""Stage 2: distill the teacher's latent geometry into a student, then finish with QAT.

The target space is the teacher latent projected onto its top principal directions. The
projection is orthonormal, so squared L2 in student space (the planner's cost) equals the
teacher's cost restricted to that subspace.

Losses, all on real frames (the teacher's own predictor is never imitated):

    enc    || E(x_t) - y_t ||^2
    dyn    || rollout_k(E(x_t), a) - y_{t+k} ||^2, averaged over k = 1..5 blocks
    prop   Huber(proposal(z_t, z_{t+5}), expert actions), detached from the encoder
"""

from __future__ import annotations

import json
import math
import time
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from jepa_pusht.data import ExpertData
from jepa_pusht.spec import ACTION_BLOCK, ACTION_SPAN, HORIZON
from jepa_pusht.student import Student, StudentConfig, load_checkpoint, save_checkpoint


@dataclass(frozen=True)
class TrainConfig:
    name: str
    student: StudentConfig = field(default_factory=StudentConfig)
    bits: int = 8
    target: str = "teacher"  # "teacher" (distillation) or "self" (JEPA from scratch)
    steps: int = 20_000
    qat_steps: int = 2_000
    batch_windows: int = 64
    extra_frames: int = 256  # additional single frames per step for the encoder loss
    lr: float = 2e-3
    qat_lr: float = 2e-4
    weight_decay: float = 1e-4
    sigreg_weight: float = 0.09  # only used when target == "self"
    seed: int = 0
    expert_shards: int = 36
    augmented_shards: int = 36
    init_from: str = ""  # float checkpoint to start from; skips the float phase

    @classmethod
    def load(cls, path: str | Path) -> TrainConfig:
        values = tomllib.loads(Path(path).read_text())
        student = StudentConfig.from_dict(StudentConfig().to_dict() | values.pop("student", {}))
        return cls(student=student, **values)

    def to_dict(self) -> dict:
        return asdict(self) | {"student": self.student.to_dict()}


class LabelSet:
    """All label shards in memory, with block-aligned windows and a demo-level dev split."""

    def __init__(
        self,
        data: ExpertData,
        label_dir: str | Path,
        expert: int | None = None,
        augmented: int | None = None,
    ):
        root = Path(label_dir)
        paths = sorted(root.glob("expert-???.npz"))[:expert]
        extra = sorted(root.glob("augmented-???.npz"))[:augmented]
        if not paths:
            raise FileNotFoundError(f"no label shards in {label_dir}; run the label stage")
        self.expert_shards, self.augmented_shards = len(paths), len(extra)
        self.action_mean, self.action_std = data.action_stats()

        shards = [np.load(p) for p in paths + extra]
        episode = np.concatenate([s["episode"] for s in shards])
        step = np.concatenate([s["step"] for s in shards])
        self.latent = np.concatenate([s["latent"] for s in shards]).astype(np.float32)
        self.block = np.zeros((len(step), ACTION_SPAN), np.float32)
        self.image = np.empty((len(step), *shards[0]["image"].shape[1:]), np.uint8)
        # Trajectories are contiguous. Number them so that windows never cross a boundary.
        trajectory = np.cumsum(np.diff(step, prepend=step[0]) != ACTION_BLOCK)
        at = 0
        for shard in shards:
            here = slice(at, at + len(shard["step"]))
            self.image[here] = shard["image"]
            # A frame's block is valid only if the episode continues for a full block.
            inside = step[here] + ACTION_BLOCK < data.length[episode[here]]
            if "block" in shard:
                raw = shard["block"][inside]
            else:
                rows = (data.offset[episode[here]] + step[here])[inside]
                raw = data.action[rows[:, None] + np.arange(ACTION_BLOCK)]
            actions = (raw - self.action_mean) / self.action_std
            self.block[here][inside] = actions.reshape(-1, ACTION_SPAN)
            at = here.stop

        last = np.arange(len(step)) + HORIZON
        ok = last < len(step)
        ok[ok] = trajectory[last[ok]] == trajectory[ok]
        starts = np.flatnonzero(ok)
        dev = np.isin(data.demo[episode], data.dev_demos)
        self.dev_starts = starts[dev[starts]]
        self.train_starts = starts[~dev[starts]]
        self.train_frames = np.flatnonzero(~dev)
        self.dev_frames = np.flatnonzero(dev)

    def fit_projection(self, dim: int) -> tuple[torch.Tensor, torch.Tensor, float]:
        """Mean, orthonormal basis (192, dim) and explained variance, from training frames."""
        z = self.latent[self.train_frames].astype(np.float64)
        mean = z.mean(0)
        values, vectors = np.linalg.eigh(np.cov(z - mean, rowvar=False))
        order = np.argsort(values)[::-1][:dim]
        basis = vectors[:, order]
        return (
            torch.from_numpy(mean).float(),
            torch.from_numpy(basis.copy()).float(),
            float(values[order].sum() / values.sum()),
        )

    def blocks_for(self, starts: np.ndarray) -> np.ndarray:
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


@torch.no_grad()
def validate(student: Student, labels: LabelSet, target: np.ndarray | None) -> dict[str, float]:
    """Fraction of variance unexplained (lower is better) on held-out dev demos.

    With ``target`` None the student's own encodings are the targets (self-supervised).
    ``dyn_k`` is the open-loop error after k blocks; ``copy_5`` is the "nothing moves"
    baseline at the same horizon.
    """
    student.eval()
    starts = labels.dev_starts[:: max(1, len(labels.dev_starts) // 1500)]
    index = starts[:, None] + np.arange(HORIZON + 1)
    z = student.encode(torch.from_numpy(labels.image[index.ravel()]))
    z = z.view(len(starts), HORIZON + 1, -1)
    y = z if target is None else torch.from_numpy(target[index])
    scale = (y - y.mean((0, 1))).square().mean()
    blocks = torch.from_numpy(labels.blocks_for(starts))
    rolled = student.rollout(z[:, 0], blocks)
    metrics = {"enc": float((z - y).square().mean() / scale)}
    for k in (1, 3, 5):
        metrics[f"dyn_{k}"] = float((rolled[:, k - 1] - y[:, k]).square().mean() / scale)
    metrics["copy_5"] = float((y[:, 0] - y[:, 5]).square().mean() / scale)
    if student.prop is not None:
        out = student.propose(z[:, 0], z[:, -1])
        metrics["prop"] = float((out - blocks.flatten(1)).square().mean())
    return metrics


def train(
    config: TrainConfig,
    labels: LabelSet,
    out_dir: str | Path,
    *,
    log_every: int = 500,
    eval_every: int = 2_000,
) -> Student:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    distill = config.target == "teacher"

    if config.init_from:
        student, _ = load_checkpoint(config.init_from)
    else:
        student = Student(config.student)
    student.to(memory_format=torch.channels_last)
    target = None
    if distill:
        mean, basis, explained = labels.fit_projection(config.student.latent_dim)
        target = ((torch.from_numpy(labels.latent) - mean) @ basis).numpy()
        print(f"teacher subspace explains {explained:.4f} of latent variance")

    log = open(out / "metrics.jsonl", "a")

    def emit(record: dict) -> None:
        log.write(json.dumps(record) + "\n")
        log.flush()
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in record.items()),
              flush=True)  # fmt: skip

    def batch_loss() -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        starts = rng.choice(labels.train_starts, config.batch_windows)
        index = starts[:, None] + np.arange(HORIZON + 1)
        frames = index.ravel()
        if distill and config.extra_frames:
            frames = np.concatenate([frames, rng.choice(labels.train_frames, config.extra_frames)])
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=student.convs[0].bits == 0):
            z = student.encode(torch.from_numpy(labels.image[frames]))
        z = z.float()
        n = index.size
        window = z[:n].view(len(starts), HORIZON + 1, -1)
        blocks = torch.from_numpy(labels.blocks_for(starts))
        rolled = student.rollout(window[:, 0], blocks)
        parts = {}
        if distill:
            y = torch.from_numpy(target[frames])
            parts["enc"] = (z - y).square().mean()
            goal = y[:n].view_as(window)[:, 1:]
            parts["dyn"] = (rolled - goal).square().mean()
        else:
            parts["dyn"] = (rolled - window[:, 1:]).square().mean()
            parts["sigreg"] = config.sigreg_weight * sigreg(z)
        if student.prop is not None:
            proposal = student.propose(window[:, 0].detach(), window[:, -1].detach())
            parts["prop"] = 0.1 * F.smooth_l1_loss(proposal, blocks.flatten(1))
        return sum(parts.values()), parts

    def run_phase(phase: str, steps: int, lr: float) -> None:
        decay = [p for p in student.parameters() if p.dim() > 1]
        plain = [p for p in student.parameters() if p.dim() <= 1]
        optimizer = torch.optim.AdamW(
            [{"params": decay, "weight_decay": config.weight_decay},
             {"params": plain, "weight_decay": 0.0}], lr=lr,
        )  # fmt: skip
        warmup = min(500, max(1, steps // 10))
        schedule = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda s: min((s + 1) / warmup, 0.5 * (1 + math.cos(math.pi * s / max(1, steps)))),
        )
        started, sums = time.time(), {}
        for step in range(1, steps + 1):
            student.train()
            loss, parts = batch_loss()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at {phase} step {step}")
            for key, value in parts.items():
                sums[key] = sums.get(key, 0.0) + float(value.detach())
            if step % log_every == 0 or step == steps:
                count = (step - 1) % log_every + 1
                record = {"phase": phase, "step": step, "sec": round(time.time() - started, 1)}
                record |= {k: v / count for k, v in sums.items()}
                sums = {}
                if step % eval_every == 0 or step == steps:
                    record |= {f"dev_{k}": v for k, v in validate(student, labels, target).items()}
                emit(record)

    if not config.init_from:
        run_phase("float", config.steps, config.lr)
        save_checkpoint(out / "float.pt", student)
    student.eval()
    student.fuse_batchnorm()
    if config.qat_steps:
        student.set_bits(config.bits)
        run_phase("qat", config.qat_steps, config.qat_lr)
    save_checkpoint(out / "final.pt", student, bits=config.bits)
    log.close()
    return student.eval()
