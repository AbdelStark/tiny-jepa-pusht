"""Student world model. Every operation has an exact integer counterpart in `integer.py`."""

from __future__ import annotations

import itertools
import pickle
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn.functional as F
from torch import nn

from jepa_pusht.errors import Invalid, StageError, fail
from jepa_pusht.provenance import (
    HASH,
    Manifest,
    Ref,
    fields,
    read_json,
    sibling,
    validate_manifest,
    verify_ref,
)
from jepa_pusht.quant import fake_quant
from jepa_pusht.spec import ACTION_SPAN, IMG_SIZE, PLAN_LEN


@dataclass(frozen=True)
class StudentConfig:
    latent_dim: int = 96
    channels: tuple[int, int, int, int] = (16, 32, 48, 32)
    pred_hidden: int = 192
    prop_hidden: int = 64  # 0 disables the proposal network

    def __post_init__(self) -> None:
        if not isinstance(self.channels, tuple) or len(self.channels) != 4:
            fail("E_CONFIG", "channels")
        if not all(
            type(v) is int
            for v in (self.latent_dim, *self.channels, self.pred_hidden, self.prop_hidden)
        ):
            fail("E_CONFIG", "student")
        if not (
            1 <= self.latent_dim <= 192
            and all(1 <= c <= 128 for c in self.channels)
            and 1 <= self.pred_hidden <= 512
            and 0 <= self.prop_hidden <= 256
        ):
            fail("E_CONFIG", "student")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self) | {"channels": list(self.channels)}

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> StudentConfig:
        if (
            not isinstance(values, dict)
            or set(values) != set(cls.__dataclass_fields__)
            or not isinstance(values.get("channels"), list)
        ):
            fail("E_CONFIG", "student")
        return cls(**values | {"channels": tuple(values["channels"])})


class QuantConv(nn.Conv2d):
    """3x3 stride-2 convolution; fake-quantizes its weight when ``bits`` is set."""

    bias: nn.Parameter

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(in_channels, out_channels, 3, stride=2, padding=1)
        self.bits = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, fake_quant(self.weight, self.bits), self.bias, 2, 1)


class QuantLinear(nn.Linear):
    bias: nn.Parameter

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__(in_features, out_features)
        self.bits = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, fake_quant(self.weight, self.bits), self.bias)


if TYPE_CHECKING:
    # Student always constructs affine norms with running statistics.
    class _TrackedNorm(nn.BatchNorm2d):
        running_mean: torch.Tensor
        running_var: torch.Tensor


class Student(nn.Module):
    def __init__(self, config: StudentConfig) -> None:
        super().__init__()
        self.config = config
        widths = (3, *config.channels)
        self.convs = nn.ModuleList(QuantConv(a, b) for a, b in itertools.pairwise(widths))
        self.norms = nn.ModuleList(nn.BatchNorm2d(c) for c in config.channels)
        side = IMG_SIZE // 16
        d, h, p = config.latent_dim, config.pred_hidden, config.prop_hidden
        self.fc = QuantLinear(config.channels[-1] * side * side, d)
        self.pred = nn.ModuleList(
            [QuantLinear(d + ACTION_SPAN, h), QuantLinear(h, h), QuantLinear(h, d)]
        )
        output = cast(QuantLinear, self.pred[2])
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)
        self.prop = nn.ModuleList([QuantLinear(2 * d, p), QuantLinear(p, PLAN_LEN)]) if p else None

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """uint8 images (N, H, W, 3) -> latents (N, latent_dim)."""
        if (
            images.ndim != 4
            or images.shape[1:] != (64, 64, 3)
            or images.dtype != torch.uint8
            or images.device.type != "cpu"
            or not len(images)
        ):
            fail("E_INPUT", "images")
        x = (2.0 * images.permute(0, 3, 1, 2).float() - 255.0) / 255.0
        for conv, norm in zip(self.convs, self.norms):
            x = F.relu(norm(conv(x)))
        encoded: torch.Tensor = self.fc(x.flatten(1))
        return encoded

    def step(self, z: torch.Tensor, block: torch.Tensor) -> torch.Tensor:
        if (
            z.ndim != 2
            or z.shape[1] != self.config.latent_dim
            or z.dtype != torch.float32
            or z.device.type != "cpu"
            or block.shape != (len(z), ACTION_SPAN)
            or block.dtype != torch.float32
            or block.device.type != "cpu"
        ):
            fail("E_INPUT", "step")
        h = F.relu(self.pred[0](torch.cat([z, block], dim=-1)))
        delta: torch.Tensor = self.pred[2](F.relu(self.pred[1](h)))
        return z + delta

    def rollout(self, z: torch.Tensor, blocks: torch.Tensor) -> torch.Tensor:
        """z (N, D), blocks (N, T, span) -> latents after each block (N, T, D)."""
        states = []
        for t in range(blocks.shape[1]):
            z = self.step(z, blocks[:, t])
            states.append(z)
        return torch.stack(states, dim=1)

    def propose(self, z: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        if (
            self.prop is None
            or z.ndim != 2
            or z.shape[1] != self.config.latent_dim
            or z.shape != goal.shape
            or z.dtype != torch.float32
            or goal.dtype != z.dtype
            or z.device.type != "cpu"
            or goal.device != z.device
        ):
            fail("E_INPUT", "proposal")
        proposal: torch.Tensor = self.prop[1](F.relu(self.prop[0](torch.cat([z, goal], dim=-1))))
        return proposal

    @torch.no_grad()
    def fuse_batchnorm(self) -> None:
        """Fold BatchNorm into the convolutions so the deployed graph is conv + ReLU."""
        if self.training:
            fail("E_CONFIG", "fusion")
        if all(isinstance(n, nn.Identity) for n in self.norms):
            return
        if not all(isinstance(n, nn.BatchNorm2d) and not n.training for n in self.norms):
            fail("E_CONFIG", "fusion")
        for layer in self.norms:
            norm = cast("_TrackedNorm", layer)
            if not all(
                torch.isfinite(t).all()
                for t in (norm.weight, norm.bias, norm.running_mean, norm.running_var)
            ) or not torch.all(norm.running_var + norm.eps > 0):
                fail("E_NUMERIC", "fusion")
        for i, (kernel, layer) in enumerate(zip(self.convs, self.norms, strict=True)):
            conv = cast(QuantConv, kernel)
            norm = cast("_TrackedNorm", layer)
            gain = norm.weight / torch.sqrt(norm.running_var + norm.eps)
            conv.weight.mul_(gain.view(-1, 1, 1, 1))
            conv.bias.copy_((conv.bias - norm.running_mean) * gain + norm.bias)
            self.norms[i] = nn.Identity()

    def set_bits(self, bits: int) -> None:
        if type(bits) is not int or bits not in (0, 4, 8):
            fail("E_CONFIG", "bits")
        for module in self.modules():
            if isinstance(module, QuantConv | QuantLinear):
                module.bits = bits

    def quant_layers(self) -> dict[str, QuantConv | QuantLinear]:
        """Deployed layer name -> module, in file order."""
        layers = {f"enc.conv{i}": m for i, m in enumerate(self.convs)}
        layers["enc.fc"] = self.fc
        layers |= {f"pred.fc{i}": m for i, m in enumerate(self.pred)}
        if self.prop is not None:
            layers |= {f"prop.fc{i}": m for i, m in enumerate(self.prop)}
        return cast(dict[str, QuantConv | QuantLinear], layers)


def validate_state(student: Student, state: dict[str, torch.Tensor]) -> None:
    expected = student.state_dict()
    if not isinstance(state, dict) or set(state) != set(expected):
        fail("E_CHECKPOINT", "keys")
    for key, t in state.items():
        if (
            not isinstance(t, torch.Tensor)
            or t.device.type != "cpu"
            or t.layout != torch.strided
            or t.dtype != expected[key].dtype
            or t.shape != expected[key].shape
        ):
            fail("E_CHECKPOINT", "state")
        if not torch.isfinite(t).all() or (key.endswith("running_var") and torch.any(t < 0)):
            fail("E_NUMERIC", "state")


def save_checkpoint(
    path: Path, student: Student, *, bits: int, projection_sha256: str, run_id: str
) -> None:
    fused = all(isinstance(n, nn.Identity) for n in student.norms)
    if (
        type(bits) is not int
        or bits not in (0, 4, 8)
        or fused != (bits != 0)
        or any(m.bits != bits for m in student.quant_layers().values())
    ):
        fail("E_CHECKPOINT", "bits")
    if not HASH.fullmatch(projection_sha256) or not HASH.fullmatch(run_id):
        fail("E_CHECKPOINT", "identity")
    state = student.state_dict()
    validate_state(student, state)
    checkpoint = {
        "schema": 1,
        "kind": "checkpoint",
        "config": student.config.to_dict(),
        "fused": fused,
        "bits": bits,
        "state": state,
        "projection_sha256": projection_sha256,
        "run_id": run_id,
    }
    with sibling(path) as tmp, tmp.open("wb") as stream:
        torch.save(checkpoint, stream)


def output_ref(run: Manifest, filename: str) -> Ref:
    refs = [r for r in run["outputs"] if Path(r["path"]).name == filename]
    if len(refs) != 1:
        fail("E_CHECKPOINT", "parent")
    return refs[0]


def load_checkpoint(
    path: str | Path, *, run: Manifest | None = None
) -> tuple[Student, dict[str, Any]]:
    """Load only weights from a completed, trusted local run and check its stored identity."""
    path = Path(path)
    run = validate_manifest(run if run is not None else read_json(path.parent / "manifest.json"))
    expected = output_ref(run, path.name)
    if (
        run["stage"] != "train"
        or path.name not in ("float.pt", "final.pt")
        or expected["size"] > 16 << 20
    ):
        fail("E_CHECKPOINT", "source")
    verify_ref(path, expected)
    try:
        payload = fields(
            torch.load(path, map_location="cpu", weights_only=True),
            "config fused state bits projection_sha256 run_id",
            kind="checkpoint",
        )
        student = Student(StudentConfig.from_dict(payload["config"]))
        fused = path.name == "final.pt"
        bits = payload["bits"]
        if (
            payload["fused"] is not fused
            or type(bits) is not int
            or bits not in (0, 4, 8)
            or fused != (bits != 0)
            or payload["run_id"] != run["run_id"]
            or not isinstance(payload["projection_sha256"], str)
            or not HASH.fullmatch(payload["projection_sha256"])
        ):
            fail("E_CHECKPOINT", "identity")
        if any(Path(r["path"]).name == "projection.npz" for r in run["outputs"]):
            basis = output_ref(run, "projection.npz")
            verify_ref(path.parent / "projection.npz", basis)
            if basis["sha256"] != payload["projection_sha256"]:
                fail("E_CHECKPOINT", "projection")
        if fused:
            student.norms = nn.ModuleList(nn.Identity() for _ in student.norms)
        validate_state(student, payload["state"])
        student.load_state_dict(payload["state"], strict=True)
        student.set_bits(bits)
    except (
        StageError,
        TypeError,
        ValueError,
        RuntimeError,
        KeyError,
        pickle.UnpicklingError,
        EOFError,
    ) as exc:
        raise Invalid("E_CHECKPOINT", "payload") from exc
    return student.eval(), payload
