from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from jepa_pusht.spec import (
    ACTION_BLOCK,
    ACTION_DIM,
    DEFAULT_CHANNELS,
    DEFAULT_PRED_HIDDEN,
    DEFAULT_PROP_HIDDEN,
    HORIZON,
    IMG_SIZE,
    TEACHER_LATENT,
)


@dataclass
class StudentConfig:
    img_size: int = IMG_SIZE
    latent_dim: int = 32
    channels: tuple[int, int, int, int] = DEFAULT_CHANNELS
    pred_hidden: int = DEFAULT_PRED_HIDDEN
    prop_hidden: int = DEFAULT_PROP_HIDDEN
    use_proposal: bool = True
    action_dim: int = ACTION_DIM
    action_block: int = ACTION_BLOCK
    horizon: int = HORIZON

    @property
    def action_span(self) -> int:
        return self.action_dim * self.action_block


class ConvEncoder(nn.Module):
    def __init__(self, config: StudentConfig) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_c = 3
        for out_c in config.channels:
            layers.append(nn.Conv2d(in_c, out_c, kernel_size=3, stride=2, padding=1))
            layers.append(nn.ReLU(inplace=True))
            in_c = out_c
        self.conv = nn.Sequential(*layers)
        self.fc = nn.Linear(config.channels[-1], config.latent_dim)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        feat = self.conv(image)
        pooled = feat.mean(dim=(2, 3))
        return self.fc(pooled)


class DynamicsPredictor(nn.Module):
    def __init__(self, config: StudentConfig) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.latent_dim + config.action_span, config.pred_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(config.pred_hidden, config.pred_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(config.pred_hidden, config.latent_dim),
        )

    def forward(self, latent: torch.Tensor, action_block: torch.Tensor) -> torch.Tensor:
        flat = action_block.reshape(action_block.shape[0], -1)
        delta = self.net(torch.cat([latent, flat], dim=-1))
        return latent + delta


class ProposalNet(nn.Module):
    def __init__(self, config: StudentConfig) -> None:
        super().__init__()
        out_dim = config.horizon * config.action_span
        self.net = nn.Sequential(
            nn.Linear(config.latent_dim * 2, config.prop_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(config.prop_hidden, out_dim),
            nn.Tanh(),
        )
        self.horizon = config.horizon
        self.action_span = config.action_span

    def forward(self, latent: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        raw = self.net(torch.cat([latent, goal], dim=-1))
        return raw.reshape(latent.shape[0], self.horizon, self.action_span)


class StudentWorldModel(nn.Module):
    def __init__(self, config: StudentConfig | None = None) -> None:
        super().__init__()
        self.config = config or StudentConfig()
        self.encoder = ConvEncoder(self.config)
        self.predictor = DynamicsPredictor(self.config)
        self.proposal = ProposalNet(self.config) if self.config.use_proposal else None
        self.to_teacher = nn.Linear(self.config.latent_dim, TEACHER_LATENT)

    def encode(self, image: torch.Tensor) -> torch.Tensor:
        return self.encoder(image)

    def forward(
        self,
        image: torch.Tensor,
        action_block: torch.Tensor,
        next_image: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        z = self.encode(image)
        z_next = self.encode(next_image)
        pred = self.predictor(z, action_block)
        return {
            "z": z,
            "z_next": z_next,
            "pred": pred,
            "teacher_hat": self.to_teacher(z),
        }


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
