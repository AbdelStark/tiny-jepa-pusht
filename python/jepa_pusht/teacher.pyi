"""The implementation bytes identify cached teacher labels. See labels.settings."""

from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray

from jepa_pusht.provenance import Ref

TEACHER_REPO: str
TEACHER_REVISION: str
WEIGHTS_SHA256: str
CONFIG_SHA256: str
IMAGENET_MEAN: tuple[float, float, float]
IMAGENET_STD: tuple[float, float, float]
FILES: list[Ref]
PREDICTOR: dict[str, int | float]
PROJECTOR: dict[str, int]
EMBEDDER: dict[str, int]
ENCODER: dict[str, str | int | bool]

class _Teacher(torch.nn.Module):
    def encode(self, info: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]: ...
    def get_cost(
        self, info_dict: dict[str, torch.Tensor], action_candidates: torch.Tensor
    ) -> torch.Tensor: ...

def download_teacher(root: str | Path) -> Path: ...
def verify_teacher(root: Path) -> None: ...
def load_teacher(root: str | Path) -> _Teacher: ...
def normalize(frames: torch.Tensor) -> torch.Tensor: ...
def encode_frames(model: _Teacher, frames_hwc: NDArray[np.uint8]) -> NDArray[np.float32]: ...
