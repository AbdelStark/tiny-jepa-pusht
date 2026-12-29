"""Keep the producer byte-identical for existing receipts. See settings()."""

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from jepa_pusht.data import ExpertData
from jepa_pusht.provenance import Ref

LABEL_SEED: int
EPISODES_PER_SHARD: int
BATCH: int

_Plan = tuple[NDArray[np.int64], NDArray[np.int64]]

def plan_shards(data: ExpertData) -> list[_Plan]: ...
def row_plan(data: ExpertData, shard: _Plan) -> _Plan: ...
def renderer() -> str: ...
def settings() -> dict[str, Any]: ...
def shard_path(index: int) -> str: ...
def receipt(
    data: ExpertData,
    index: int,
    archive: Ref,
    producer: str,
    ep: NDArray[np.int64],
    step: NDArray[np.int64],
) -> dict[str, Any]: ...
def verify_shard(
    data: ExpertData, directory: Path, index: int, plan: _Plan, *, producer: str | None = None
) -> dict[str, Any]: ...
def read_shard(
    data: ExpertData, directory: Path, index: int, plan: _Plan, *, producer: str | None = None
) -> tuple[dict[str, Any], dict[str, np.ndarray]]: ...
def write_shard(
    data: ExpertData,
    directory: Path,
    index: int,
    producer: str,
    image: NDArray[np.uint8],
    latent: NDArray[np.float32],
    ep: NDArray[np.int64],
    step: NDArray[np.int64],
) -> Ref: ...
def build_labels(
    data: ExpertData,
    teacher_dir: str | Path,
    out_dir: str | Path,
    *,
    max_shards: int | None = None,
    render_workers: int = 1,
    batch: int = 64,
) -> None: ...
