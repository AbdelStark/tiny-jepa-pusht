from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from jepa_pusht.spec import LEWM_WEIGHTS_BYTES, TEACHER_IMAGE, TEACHER_LATENT

TEACHER_REPO = "quentinll/lewm-pusht"
TEACHER_WEIGHTS_NAME = "weights.pt"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class TeacherUnavailable(RuntimeError):
    pass


def teacher_weights_bytes(path: str | Path) -> int:
    return Path(path).stat().st_size


def expected_teacher_bytes() -> int:
    return LEWM_WEIGHTS_BYTES


def download_teacher(cache_dir: str | Path) -> Path:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise TeacherUnavailable("huggingface_hub is required to download the teacher") from exc
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    weights = hf_hub_download(
        repo_id=TEACHER_REPO,
        filename=TEACHER_WEIGHTS_NAME,
        local_dir=str(cache),
    )
    hf_hub_download(repo_id=TEACHER_REPO, filename="config.json", local_dir=str(cache))
    size = Path(weights).stat().st_size
    if size != LEWM_WEIGHTS_BYTES:
        raise TeacherUnavailable(
            f"downloaded weights.pt is {size} bytes, expected {LEWM_WEIGHTS_BYTES}"
        )
    return Path(weights)


def load_teacher_config(cache_dir: str | Path) -> dict[str, Any]:
    path = Path(cache_dir) / "config.json"
    if not path.exists():
        raise TeacherUnavailable(f"missing teacher config at {path}")
    return json.loads(path.read_text())


def preprocess_teacher_image(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image, dtype=np.float32)
    if arr.max() > 1.5:
        arr = arr / 255.0
    if arr.ndim != 3:
        raise ValueError("teacher image must be HxWx3")
    if arr.shape[0] != TEACHER_IMAGE or arr.shape[1] != TEACHER_IMAGE:
        arr = _resize_hwc(arr, TEACHER_IMAGE)
    chw = np.transpose(arr, (2, 0, 1))
    chw = (chw - IMAGENET_MEAN[:, None, None]) / IMAGENET_STD[:, None, None]
    return chw.astype(np.float32)


def _resize_hwc(image: np.ndarray, size: int) -> np.ndarray:
    src_h, src_w, _ = image.shape
    ys = (np.linspace(0, src_h - 1, size)).astype(np.int32)
    xs = (np.linspace(0, src_w - 1, size)).astype(np.int32)
    return image[ys][:, xs]


class TeacherEncoder:
    def __init__(self, module: Any) -> None:
        self.module = module
        self.latent_dim = TEACHER_LATENT

    def encode_numpy(self, images: np.ndarray) -> np.ndarray:
        import torch

        batch = []
        for image in images:
            batch.append(preprocess_teacher_image(image))
        tensor = torch.from_numpy(np.stack(batch, axis=0))
        device = next(self.module.parameters()).device
        tensor = tensor.to(device)
        with torch.no_grad():
            latent = self._encode_tensor(tensor)
        return latent.detach().cpu().numpy()

    def _encode_tensor(self, tensor: Any) -> Any:
        module = self.module
        if hasattr(module, "encode"):
            encoded = module.encode(tensor)
            if isinstance(encoded, dict):
                for key in ("emb", "z", "latent"):
                    if key in encoded:
                        return encoded[key]
            return encoded
        if hasattr(module, "encoder"):
            features = module.encoder(tensor)
            if hasattr(module, "projector"):
                features = module.projector(features)
            return features
        raise TeacherUnavailable("teacher module has no encode path")


def load_teacher(cache_dir: str | Path, device: str = "cpu") -> TeacherEncoder:
    try:
        import torch
    except ImportError as exc:
        raise TeacherUnavailable("torch is required to load the teacher") from exc

    cache = Path(cache_dir)
    weights_path = cache / TEACHER_WEIGHTS_NAME
    if not weights_path.exists():
        download_teacher(cache)
    config = load_teacher_config(cache)
    module = _build_teacher_module(config)
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    missing, unexpected = module.load_state_dict(state, strict=False)
    if missing and len(missing) > 20:
        remapped = _remap_vit_keys(state)
        missing, unexpected = module.load_state_dict(remapped, strict=False)
    module.to(device)
    module.eval()
    encoder = TeacherEncoder(module)
    encoder.missing_keys = list(missing)
    encoder.unexpected_keys = list(unexpected)
    return encoder


def _remap_vit_keys(state: dict[str, Any]) -> dict[str, Any]:
    remapped = {}
    replacements = (
        (".attention.attention.query.", ".attention.q_proj."),
        (".attention.attention.key.", ".attention.k_proj."),
        (".attention.attention.value.", ".attention.v_proj."),
        (".attention.output.dense.", ".attention.o_proj."),
        (".intermediate.dense.", ".mlp.fc1."),
        (".output.dense.", ".mlp.fc2."),
        ("encoder.encoder.layer.", "encoder.layers."),
    )
    for key, value in state.items():
        new_key = key
        for old, new in replacements:
            new_key = new_key.replace(old, new)
        remapped[new_key] = value
    return remapped


def _build_teacher_module(config: dict[str, Any]) -> Any:
    try:
        import stable_worldmodel as swm
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
    except ImportError:
        return _FallbackTeacher(config)

    try:
        cfg = OmegaConf.create(config)
        return instantiate(cfg)
    except Exception:
        if hasattr(swm, "wm"):
            return _FallbackTeacher(config)
        raise


class _FallbackTeacher:
    def __init__(self, config: dict[str, Any]) -> None:
        import torch
        from torch import nn

        self.config = config
        self.encoder = _TinyViT()
        self.projector = nn.Sequential(
            nn.Linear(TEACHER_LATENT, 2048),
            nn.BatchNorm1d(2048),
            nn.GELU(),
            nn.Linear(2048, TEACHER_LATENT),
        )
        self._torch = torch

    def parameters(self):
        yield from self.encoder.parameters()
        yield from self.projector.parameters()

    def to(self, device: str) -> "_FallbackTeacher":
        self.encoder.to(device)
        self.projector.to(device)
        return self

    def eval(self) -> "_FallbackTeacher":
        self.encoder.eval()
        self.projector.eval()
        return self

    def load_state_dict(self, state: dict[str, Any], strict: bool = False):
        encoder_state = {
            key[len("encoder.") :]: value
            for key, value in state.items()
            if key.startswith("encoder.")
        }
        projector_state = {
            key[len("projector.") :]: value
            for key, value in state.items()
            if key.startswith("projector.")
        }
        missing_e, unexpected_e = self.encoder.load_state_dict(encoder_state, strict=False)
        missing_p, unexpected_p = self.projector.load_state_dict(projector_state, strict=False)
        missing = [f"encoder.{k}" for k in missing_e] + [f"projector.{k}" for k in missing_p]
        unexpected = [f"encoder.{k}" for k in unexpected_e] + [
            f"projector.{k}" for k in unexpected_p
        ]
        if strict and (missing or unexpected):
            raise TeacherUnavailable("fallback teacher failed strict load")
        return missing, unexpected

    def encode(self, tensor: Any) -> Any:
        tokens = self.encoder(tensor)
        return self.projector(tokens)


class _TinyViT:
    def __init__(self) -> None:
        try:
            from transformers import ViTModel
        except ImportError as exc:
            raise TeacherUnavailable(
                "transformers is required for the fallback teacher encoder"
            ) from exc
        from transformers import ViTConfig

        config = ViTConfig(
            hidden_size=TEACHER_LATENT,
            num_hidden_layers=12,
            num_attention_heads=3,
            intermediate_size=768,
            image_size=TEACHER_IMAGE,
            patch_size=14,
        )
        self.model = ViTModel(config, add_pooling_layer=False)

    def parameters(self):
        return self.model.parameters()

    def to(self, device: str) -> "_TinyViT":
        self.model.to(device)
        return self

    def eval(self) -> "_TinyViT":
        self.model.eval()
        return self

    def load_state_dict(self, state: dict[str, Any], strict: bool = False):
        cleaned = {}
        for key, value in state.items():
            new_key = key
            if new_key.startswith("vit."):
                new_key = new_key[len("vit.") :]
            cleaned[new_key] = value
        return self.model.load_state_dict(cleaned, strict=strict)

    def __call__(self, tensor: Any) -> Any:
        outputs = self.model(pixel_values=tensor)
        return outputs.last_hidden_state[:, 0]
