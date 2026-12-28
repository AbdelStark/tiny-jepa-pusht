"""The public LeWM Push-T checkpoint, loaded strictly and unmodified."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from jepa_pusht.data import fetch_verified

TEACHER_REPO = "quentinll/lewm-pusht"
TEACHER_REVISION = "22b330c28c27ead4bfd1888615af1340e3fe9052"
WEIGHTS_SHA256 = "48938400ae3464c9680731287f583a9cb516f55a8ec64ea13a91be47fb15b607"
CONFIG_SHA256 = "2564086e961e7b5c7c04dffc451091115b389a590645ff19653c64fd0bc16e09"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def download_teacher(root: str | Path) -> Path:
    root = Path(root)
    base = f"https://huggingface.co/{TEACHER_REPO}/resolve/{TEACHER_REVISION}"
    fetch_verified(f"{base}/weights.pt", root / "weights.pt", WEIGHTS_SHA256)
    fetch_verified(f"{base}/config.json", root / "config.json", CONFIG_SHA256)
    return root


def load_teacher(root: str | Path) -> nn.Module:
    from stable_worldmodel.wm.lewm import LeWM
    from stable_worldmodel.wm.lewm.module import MLP, Embedder, Predictor
    from transformers import ViTConfig, ViTModel

    root = Path(root)
    config = json.loads((root / "config.json").read_text())

    def kwargs(key: str) -> dict:
        return {k: v for k, v in config[key].items() if k not in ("_target_", "norm_fn")}

    encoder = ViTModel(
        ViTConfig(
            hidden_size=192,
            num_hidden_layers=12,
            num_attention_heads=3,
            intermediate_size=768,
            image_size=config["encoder"]["image_size"],
            patch_size=config["encoder"]["patch_size"],
        ),
        add_pooling_layer=False,
        use_mask_token=False,
    )
    model = LeWM(
        encoder,
        Predictor(**kwargs("predictor")),
        Embedder(**kwargs("action_encoder")),
        MLP(**kwargs("projector"), norm_fn=nn.BatchNorm1d),
        MLP(**kwargs("pred_proj"), norm_fn=nn.BatchNorm1d),
    )
    state = torch.load(root / "weights.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)


def normalize(frames: torch.Tensor) -> torch.Tensor:
    """uint8 (..., 3, H, W) to ImageNet-normalized float."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (frames.float() / 255.0 - mean) / std


@torch.inference_mode()
def encode_frames(model: nn.Module, frames_hwc: np.ndarray) -> np.ndarray:
    """Teacher latents (N, 192) for uint8 224x224 frames, using bf16 autocast."""
    pixels = normalize(torch.from_numpy(frames_hwc).permute(0, 3, 1, 2))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        emb = model.encode({"pixels": pixels.unsqueeze(1)})["emb"]
    return emb[:, 0].float().numpy()
