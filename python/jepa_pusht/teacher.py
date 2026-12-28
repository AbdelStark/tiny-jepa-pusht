"""Strictly pinned teacher with fixed, locally selected constructors."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from jepa_pusht.acquisition import fetch_verified
from jepa_pusht.errors import Invalid, fail
from jepa_pusht.provenance import Ref, read_json, resolve_output, verify_ref

if TYPE_CHECKING:
    import torch
    from torch import nn

TEACHER_REPO = "quentinll/lewm-pusht"
TEACHER_REVISION = "22b330c28c27ead4bfd1888615af1340e3fe9052"
WEIGHTS_SHA256 = "48938400ae3464c9680731287f583a9cb516f55a8ec64ea13a91be47fb15b607"
CONFIG_SHA256 = "2564086e961e7b5c7c04dffc451091115b389a590645ff19653c64fd0bc16e09"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


FILES = [
    Ref(path="work/teacher/weights.pt", sha256=WEIGHTS_SHA256, size=72_290_721),
    Ref(path="work/teacher/config.json", sha256=CONFIG_SHA256, size=1313),
]
PREDICTOR = {
    "num_frames": 3,
    "input_dim": 192,
    "hidden_dim": 192,
    "output_dim": 192,
    "depth": 6,
    "heads": 16,
    "mlp_dim": 2048,
    "dim_head": 64,
    "dropout": 0.1,
    "emb_dropout": 0.0,
}
PROJECTOR = {"input_dim": 192, "output_dim": 192, "hidden_dim": 2048}
EMBEDDER = {"input_dim": 10, "emb_dim": 192}
ENCODER = {
    "size": "tiny",
    "patch_size": 14,
    "image_size": 224,
    "pretrained": False,
    "use_mask_token": False,
}


def download_teacher(root: str | Path) -> Path:
    base = f"https://huggingface.co/{TEACHER_REPO}/resolve/{TEACHER_REVISION}"
    root = Path(root)
    for pin in FILES:
        name = Path(pin["path"]).name
        fetch_verified(f"{base}/{name}", resolve_output(root, name), pin["sha256"], pin["size"])
    return root


def verify_teacher(root: Path) -> None:
    for pin in FILES:
        verify_ref(resolve_output(root, Path(pin["path"]).name), pin)
    config = read_json(root / "config.json")
    expected = {
        "encoder": ENCODER,
        "action_encoder": EMBEDDER,
        "predictor": PREDICTOR,
        "projector": PROJECTOR,
        "pred_proj": PROJECTOR,
    }
    if set(config) != set(expected) | {"_target_"}:
        fail("E_CHECKPOINT", "config")
    for key, allowed in expected.items():
        fields = config[key]
        ignored = {"_target_", "norm_fn"} if key in ("projector", "pred_proj") else {"_target_"}
        if (
            not isinstance(fields, dict)
            or set(fields) - ignored != set(allowed)
            or any(type(fields[k]) is not type(v) or fields[k] != v for k, v in allowed.items())
        ):
            fail("E_CHECKPOINT", key)


def load_teacher(root: str | Path) -> nn.Module:
    root = Path(root)
    verify_teacher(root)
    import torch
    from stable_worldmodel.wm.lewm import LeWM
    from stable_worldmodel.wm.lewm.module import MLP, Embedder, Predictor
    from torch import nn
    from transformers import ViTConfig, ViTModel

    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        probe = torch.ones((2, 2), dtype=torch.float32)
        if (probe @ probe).dtype != torch.bfloat16:
            fail("E_DEPENDENCY", "bf16")
    encoder = ViTModel(
        ViTConfig(
            hidden_size=192,
            num_hidden_layers=12,
            num_attention_heads=3,
            intermediate_size=768,
            image_size=224,
            patch_size=14,
        ),
        add_pooling_layer=False,
        use_mask_token=False,
    )
    model = LeWM(
        encoder,
        Predictor(**PREDICTOR),
        Embedder(**EMBEDDER),
        MLP(**PROJECTOR, norm_fn=nn.BatchNorm1d),
        MLP(**PROJECTOR, norm_fn=nn.BatchNorm1d),
    )
    try:
        state = torch.load(root / "weights.pt", map_location="cpu", weights_only=True)
        allowed = model.state_dict()
        if not isinstance(state, dict) or set(state) != set(allowed):
            fail("E_CHECKPOINT", "teacher")
        for key, t in state.items():
            if (
                not isinstance(t, torch.Tensor)
                or t.dtype != allowed[key].dtype
                or t.shape != allowed[key].shape
                or not torch.isfinite(t).all()
            ):
                fail("E_CHECKPOINT", "teacher")
        model.load_state_dict(state, strict=True)
    except (RuntimeError, TypeError, pickle.UnpicklingError, EOFError, ValueError) as error:
        raise Invalid("E_CHECKPOINT", "teacher") from error
    return model.eval().requires_grad_(False)


def normalize(frames: torch.Tensor) -> torch.Tensor:
    """Convert channel-first RGB bytes to the teacher's float32 input domain."""
    import torch

    if (
        frames.device.type != "cpu"
        or frames.dtype != torch.uint8
        or frames.ndim < 3
        or frames.shape[-3] != 3
    ):
        fail("E_INPUT", "frames")
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
    return (frames.float() / 255.0 - mean) / std


def encode_frames(model: nn.Module, frames_hwc: np.ndarray) -> np.ndarray:
    import torch

    if (
        model.training
        or any(p.requires_grad for p in model.parameters())
        or frames_hwc.dtype != np.uint8
        or frames_hwc.ndim != 4
        or frames_hwc.shape[1:] != (224, 224, 3)
        or not 1 <= len(frames_hwc) <= 64
    ):
        fail("E_INPUT", "teacher_frames")
    with torch.inference_mode():
        pixels = normalize(torch.from_numpy(np.ascontiguousarray(frames_hwc)).permute(0, 3, 1, 2))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            emb = model.encode({"pixels": pixels.unsqueeze(1)})["emb"]
        result = emb[:, 0].float().numpy()
    if result.shape != (len(frames_hwc), 192) or not np.isfinite(result).all():
        fail("E_NUMERIC", "teacher")
    return result
