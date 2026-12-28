"""Ordered teacher inference and verifiable, restartable NPZ shards."""

from __future__ import annotations

import multiprocessing
import zipfile
from collections import deque
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from multiprocessing.util import Finalize
from pathlib import Path
from typing import Any

import numpy as np

from jepa_pusht import teacher
from jepa_pusht.data import SOURCES, ExpertData
from jepa_pusht.errors import ExecutionError, Invalid, StageError, fail
from jepa_pusht.pipeline import progress
from jepa_pusht.provenance import (
    COMMIT,
    Ref,
    checked_ref,
    digest,
    fields,
    git_state,
    preflight,
    read_json,
    ref,
    reservation,
    resolve_output,
    resolve_root,
    sha256_file,
    sibling,
    verify_ref,
    write_json,
)
from jepa_pusht.spec import ACTION_BLOCK

LABEL_SEED = 7
EPISODES_PER_SHARD = 256
BATCH = 64
_LAYOUT = {
    "image": ("|u1", (64, 64, 3)),
    "latent": ("<f2", (192,)),
    "episode": ("<i8", ()),
    "step": ("<i8", ()),
}
_ENV = None


def _render_episode(states: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    global _ENV
    from jepa_pusht.render import make_env, render_state, to_student

    if _ENV is None:
        _ENV = make_env()
        Finalize(None, _ENV.close, exitpriority=1)
    frames = np.stack([render_state(_ENV, state) for state in states])
    return frames, np.stack([to_student(f) for f in frames])


def plan_shards(data: ExpertData) -> list[tuple[np.ndarray, np.ndarray]]:
    episodes = np.concatenate([data.episodes_in("train"), data.episodes_in("dev")])
    rng = np.random.default_rng(LABEL_SEED)
    episodes = rng.permutation(episodes)
    phases = rng.integers(0, ACTION_BLOCK, size=len(episodes))
    return [
        (episodes[i : i + EPISODES_PER_SHARD], phases[i : i + EPISODES_PER_SHARD])
        for i in range(0, len(episodes), EPISODES_PER_SHARD)
    ]


def row_plan(
    data: ExpertData, shard: tuple[np.ndarray, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    episode, phase = shard
    steps = [
        np.arange(p, data.length[e] - 1, ACTION_BLOCK, dtype="<i8")
        for e, p in zip(episode, phase, strict=True)
    ]
    return np.repeat(episode, [len(t) for t in steps]), np.concatenate(steps)


def renderer() -> str:
    return ",".join(
        f"{p}={version(p)}"
        for p in ("stable-worldmodel", "pygame", "pymunk", "opencv-python-headless")
    )


def settings() -> dict[str, Any]:
    here = Path(__file__).parent
    return {
        "seed": LABEL_SEED,
        "episodes": EPISODES_PER_SHARD,
        "stride": ACTION_BLOCK,
        "batch": BATCH,
        "renderer": renderer(),
        "precision": "bf16",
        "storage": "f16",
        "source": SOURCES,
        "teacher": teacher.FILES,
        "versions": {k: version(k) for k in ("torch", "transformers", "numpy")},
        "implementation": {
            p: sha256_file(here / p) for p in ("render.py", "teacher.py", "labels.py")
        },
    }


def shard_path(index: int) -> str:
    return f"shard-{index:03d}.npz"


def receipt(
    data: ExpertData, index: int, archive: Ref, producer: str, ep: np.ndarray, step: np.ndarray
) -> dict:
    if not isinstance(producer, str) or not COMMIT.fullmatch(producer):
        fail("E_SCHEMA", "producer")
    return {
        "schema": 1,
        "kind": "shard",
        "index": index,
        "rows": len(ep),
        "archive": archive,
        "split_sha256": data.split_record()["split_sha256"],
        "plan_sha256": digest(np.column_stack((ep, step)).tolist()),
        "sources": SOURCES,
        "teacher": teacher.FILES,
        "renderer": renderer(),
        "batch": BATCH,
        "precision": "bf16",
        "storage": "f16",
        "producer": producer,
        "settings_sha256": digest(settings()),
    }


def _bounded_members(path: Path, rows: int) -> None:
    """Check all NPY headers and exact extents before asking NumPy to allocate anything."""
    with zipfile.ZipFile(path) as z:
        if sorted(z.namelist()) != sorted(f"{name}.npy" for name in _LAYOUT):
            fail("E_DATA", "members")
        for key, (dtype, tail) in _LAYOUT.items():
            entry = z.getinfo(key + ".npy")
            size = rows * int(np.prod(tail)) * np.dtype(dtype).itemsize
            if (
                entry.compress_type != zipfile.ZIP_STORED
                or entry.compress_size != entry.file_size
                or entry.file_size > size + 4096
                or entry.flag_bits & 1
            ):
                fail("E_LIMIT", "member")
            with z.open(entry) as stream:
                if np.lib.format.read_magic(stream) != (1, 0):
                    fail("E_DATA", "npy")
                shape, order, actual = np.lib.format.read_array_header_1_0(
                    stream, max_header_size=4096
                )
                if (
                    order
                    or actual != np.dtype(dtype)
                    or shape != (rows, *tail)
                    or stream.tell() + size != entry.file_size
                ):
                    fail("E_DATA", "array")


def verify_shard(
    data: ExpertData,
    directory: Path,
    index: int,
    plan: tuple[np.ndarray, np.ndarray],
    *,
    producer: str | None = None,
) -> dict[str, Any]:
    path = resolve_output(directory, shard_path(index))
    ep, step = row_plan(data, plan)
    header = read_json(path.with_suffix(".json"))
    fields(
        header,
        "index rows archive split_sha256 plan_sha256 sources teacher renderer precision storage batch producer settings_sha256",
        kind="shard",
    )
    archive = checked_ref(header["archive"])
    expected = receipt(data, index, archive, producer or header["producer"], ep, step)
    if archive["path"] != "work/labels/" + path.name or digest(
        {k: header[k] for k in expected}
    ) != digest(expected):
        fail("E_INTEGRITY", "shard")
    if archive["size"] > len(ep) * (64 * 64 * 3 + 192 * 2 + 16) + 16384:
        fail("E_LIMIT", "archive")
    verify_ref(path, archive)
    try:
        _bounded_members(path, len(ep))
    except StageError:
        raise
    except (ValueError, zipfile.BadZipFile, EOFError, KeyError) as exc:
        raise Invalid("E_DATA", "archive") from exc
    return header


def read_shard(
    data: ExpertData,
    directory: Path,
    index: int,
    plan: tuple[np.ndarray, np.ndarray],
    *,
    producer: str | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    header = verify_shard(data, directory, index, plan, producer=producer)
    ep, step = row_plan(data, plan)
    path = resolve_output(directory, shard_path(index))
    try:
        with np.load(path, allow_pickle=False, max_header_size=4096) as z:
            arrays = {key: z[key] for key in _LAYOUT}
    except StageError:
        raise
    except (ValueError, zipfile.BadZipFile, EOFError, KeyError) as exc:
        raise Invalid("E_DATA", "archive") from exc
    if (
        not np.array_equal(arrays["episode"], ep)
        or not np.array_equal(arrays["step"], step)
        or not np.isfinite(arrays["latent"]).all()
    ):
        fail("E_DATA", "shard")
    return header, arrays


def write_shard(
    data: ExpertData,
    directory: Path,
    index: int,
    producer: str,
    image: np.ndarray,
    latent: np.ndarray,
    ep: np.ndarray,
    step: np.ndarray,
) -> Ref:
    path = resolve_output(directory, shard_path(index))
    if (
        image.dtype != np.uint8
        or image.shape != (len(ep), 64, 64, 3)
        or latent.shape != (len(ep), 192)
        or len(ep) != len(step)
    ):
        fail("E_DATA", "shard")
    if not np.isfinite(latent).all() or np.any(np.abs(latent) > np.finfo(np.float16).max):
        fail("E_NUMERIC", "storage")
    stored = latent.astype("<f2")
    if not np.isfinite(stored).all() or np.any(
        np.abs(stored.astype(np.float64) - latent) > 0.0005 * np.abs(latent) + 3e-8
    ):
        fail("E_NUMERIC", "storage")
    with sibling(path) as tmp, tmp.open("wb") as stream:
        np.savez(
            stream,
            image=image,
            latent=stored,
            episode=ep.astype("<i8"),
            step=step.astype("<i8"),
        )
    archive = ref(path, "work/labels/" + path.name)
    header = receipt(data, index, archive, producer, ep, step)
    return write_json(
        path.with_suffix(".json"), header, name=archive["path"][:-3] + "json", replace=False
    )


def _batches(
    data: ExpertData, plan: tuple[np.ndarray, np.ndarray], pool: ProcessPoolExecutor, workers: int
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    # Collect in episode order. A slow earlier episode cannot grow the queue without bound.
    queue = deque()

    def take():
        try:
            return queue.popleft().result()
        except Exception as exc:
            raise ExecutionError("E_WORKER", "render") from exc

    try:
        for e, p in zip(*plan, strict=True):
            rows = np.arange(p, data.length[e] - 1, ACTION_BLOCK)
            if not len(rows):
                continue
            queue.append(pool.submit(_render_episode, data.state[data.offset[e] + rows]))
            if len(queue) == 2 * workers:
                yield take()
        while queue:
            yield take()
    finally:
        for job in queue:
            job.cancel()


def _infer(data: ExpertData, plan, model, pool, workers) -> tuple[np.ndarray, np.ndarray]:
    images = []
    latents = []
    pending = np.empty((BATCH, 224, 224, 3), np.uint8)
    used = 0
    for full, small in _batches(data, plan, pool, workers):
        if len(full) != len(small) or full.dtype != np.uint8 or full.shape[1:] != (224, 224, 3):
            fail("E_DATA", "frames")
        images.append(small)
        at = 0
        while at < len(full):
            n = min(BATCH - used, len(full) - at)
            pending[used : used + n] = full[at : at + n]
            used += n
            at += n
            if used == BATCH:
                latents.append(teacher.encode_frames(model, pending))
                used = 0
    if used:
        latents.append(teacher.encode_frames(model, pending[:used]))
    if not latents:
        fail("E_DATA", "empty")
    return np.concatenate(images), np.concatenate(latents)


def build_labels(
    data: ExpertData,
    teacher_dir: str | Path,
    out_dir: str | Path,
    *,
    max_shards: int | None = None,
    render_workers: int = 1,
    batch: int = 64,
) -> None:
    out = Path(out_dir)
    plans = plan_shards(data)
    if (
        (
            max_shards is not None
            and (type(max_shards) is not int or not 1 <= max_shards <= len(plans))
        )
        or type(render_workers) is not int
        or not 1 <= render_workers <= 32
        or batch != BATCH
    ):
        fail("E_CONFIG", "shards")
    available = len(plans)
    plans = plans[:max_shards]
    if len(plans) >= 36:
        preflight(out.parent)
    teacher.verify_teacher(Path(teacher_dir))
    producer, _ = git_state(resolve_root(Path.cwd()))
    with reservation(out):
        out.mkdir(exist_ok=True, parents=True)
        existing = sorted(out.glob("shard-*.json"))
        if len(existing) > available or [x.name for x in existing] != [
            f"shard-{i:03d}.json" for i in range(len(existing))
        ]:
            fail("E_DATA", "prefix")
        for index, plan in enumerate(plans[: len(existing)]):
            read_shard(data, out, index, plan, producer=producer)
            progress("shard", index + 1, len(plans), f"reused {len(row_plan(data, plan)[0])} rows")
        if len(existing) >= len(plans):
            return
        model = teacher.load_teacher(teacher_dir)
        with ProcessPoolExecutor(
            render_workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            for index in range(len(existing), len(plans)):
                ep, step = row_plan(data, plans[index])
                images, latents = _infer(data, plans[index], model, pool, render_workers)
                write_shard(data, out, index, producer, images, latents, ep, step)
                progress("shard", index + 1, len(plans), f"wrote {len(ep)} rows")
