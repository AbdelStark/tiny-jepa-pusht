"""Student world model. Every operation has an exact integer counterpart in `integer.py`."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

from jepa_pusht.quant import fake_quant
from jepa_pusht.spec import ACTION_SPAN, IMG_SIZE, PLAN_LEN


@dataclass(frozen=True)
class StudentConfig:
    latent_dim: int = 96
    channels: tuple[int, int, int, int] = (16, 32, 48, 32)
    pred_hidden: int = 192
    prop_hidden: int = 64  # 0 disables the proposal network

    def to_dict(self) -> dict:
        return asdict(self) | {"channels": list(self.channels)}

    @classmethod
    def from_dict(cls, values: dict) -> StudentConfig:
        return cls(**values | {"channels": tuple(values["channels"])})


class QuantConv(nn.Conv2d):
    """3x3 stride-2 convolution; fake-quantizes its weight when ``bits`` is set."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(in_channels, out_channels, 3, stride=2, padding=1)
        self.bits = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, fake_quant(self.weight, self.bits), self.bias, 2, 1)


class QuantLinear(nn.Linear):
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__(in_features, out_features)
        self.bits = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, fake_quant(self.weight, self.bits), self.bias)


class Student(nn.Module):
    def __init__(self, config: StudentConfig) -> None:
        super().__init__()
        self.config = config
        widths = (3, *config.channels)
        self.convs = nn.ModuleList(QuantConv(a, b) for a, b in zip(widths, widths[1:]))
        self.norms = nn.ModuleList(nn.BatchNorm2d(c) for c in config.channels)
        side = IMG_SIZE // 16
        d, h, p = config.latent_dim, config.pred_hidden, config.prop_hidden
        self.fc = QuantLinear(config.channels[-1] * side * side, d)
        self.pred = nn.ModuleList(
            [QuantLinear(d + ACTION_SPAN, h), QuantLinear(h, h), QuantLinear(h, d)]
        )
        nn.init.zeros_(self.pred[2].weight)
        nn.init.zeros_(self.pred[2].bias)
        self.prop = (
            nn.ModuleList([QuantLinear(2 * d, p), QuantLinear(p, PLAN_LEN)]) if p else None
        )

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """uint8 images (N, H, W, 3) -> latents (N, latent_dim)."""
        x = (2.0 * images.permute(0, 3, 1, 2).float() - 255.0) / 255.0
        for conv, norm in zip(self.convs, self.norms):
            x = F.relu(norm(conv(x)))
        return self.fc(x.flatten(1))

    def step(self, z: torch.Tensor, block: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.pred[0](torch.cat([z, block], dim=-1)))
        return z + self.pred[2](F.relu(self.pred[1](h)))

    def rollout(self, z: torch.Tensor, blocks: torch.Tensor) -> torch.Tensor:
        """z (N, D), blocks (N, T, span) -> latents after each block (N, T, D)."""
        states = []
        for t in range(blocks.shape[1]):
            z = self.step(z, blocks[:, t])
            states.append(z)
        return torch.stack(states, dim=1)

    def propose(self, z: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        return self.prop[1](F.relu(self.prop[0](torch.cat([z, goal], dim=-1))))

    @torch.no_grad()
    def fuse_batchnorm(self) -> None:
        """Fold BatchNorm into the convolutions so the deployed graph is conv + ReLU."""
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            if isinstance(norm, nn.Identity):
                continue
            gain = norm.weight / torch.sqrt(norm.running_var + norm.eps)
            conv.weight.mul_(gain.view(-1, 1, 1, 1))
            conv.bias.copy_((conv.bias - norm.running_mean) * gain + norm.bias)
            self.norms[i] = nn.Identity()

    def set_bits(self, bits: int) -> None:
        for module in self.modules():
            if isinstance(module, QuantConv | QuantLinear):
                module.bits = bits

    def quant_layers(self) -> dict[str, nn.Module]:
        """Deployed layer name -> module, in file order."""
        layers = {f"enc.conv{i}": m for i, m in enumerate(self.convs)}
        layers["enc.fc"] = self.fc
        layers |= {f"pred.fc{i}": m for i, m in enumerate(self.pred)}
        if self.prop is not None:
            layers |= {f"prop.fc{i}": m for i, m in enumerate(self.prop)}
        return layers


def save_checkpoint(path, student: Student, **extra) -> None:
    fused = isinstance(student.norms[0], nn.Identity)
    torch.save(
        {"config": student.config.to_dict(), "fused": fused, "state": student.state_dict()} | extra,
        path,
    )


def load_checkpoint(path) -> tuple[Student, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    student = Student(StudentConfig.from_dict(payload["config"]))
    if payload["fused"]:
        student.norms = nn.ModuleList(nn.Identity() for _ in student.norms)
    student.load_state_dict(payload["state"], strict=True)
    return student.eval(), payload
