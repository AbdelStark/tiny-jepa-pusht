"""Stage 1: render expert frames and label them with teacher latents.

Every episode is subsampled at the action-block stride (5) from a random phase, giving
consecutive block-level frames. Shards are written atomically in shuffled episode order,
so the stage is resumable and any prefix of shards is an unbiased sample.
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from jepa_pusht.data import ExpertData
from jepa_pusht.spec import ACTION_BLOCK

LABEL_SEED = 7
EPISODES_PER_SHARD = 256

_ENV = None


def _render_episode(states: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    global _ENV
    from jepa_pusht.render import make_env, render_state, to_student

    if _ENV is None:
        _ENV = make_env()
    frames = np.stack([render_state(_ENV, s) for s in states])
    return frames, np.stack([to_student(f) for f in frames])


def plan_shards(data: ExpertData) -> list[tuple[np.ndarray, np.ndarray]]:
    """(episodes, phases) per shard. Test demos are never rendered or labelled."""
    episodes = np.concatenate([data.episodes_in("train"), data.episodes_in("dev")])
    rng = np.random.default_rng(LABEL_SEED)
    episodes = rng.permutation(episodes)
    phases = rng.integers(0, ACTION_BLOCK, size=len(episodes))
    cuts = range(0, len(episodes), EPISODES_PER_SHARD)
    return [
        (episodes[i : i + EPISODES_PER_SHARD], phases[i : i + EPISODES_PER_SHARD]) for i in cuts
    ]


def build_labels(
    data: ExpertData,
    teacher_dir: str | Path,
    out_dir: str | Path,
    *,
    max_shards: int | None = None,
    render_workers: int = 1,
    batch: int = 64,
) -> None:
    from jepa_pusht.teacher import encode_frames, load_teacher

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    shards = plan_shards(data)[:max_shards]
    todo = [i for i in range(len(shards)) if not (out / f"shard-{i:03d}.npz").exists()]
    if not todo:
        return
    teacher = load_teacher(teacher_dir)
    with ProcessPoolExecutor(render_workers) as pool:
        for index in todo:
            started = time.time()
            episodes, phases = shards[index]
            steps = [
                np.arange(p, data.length[e] - 1, ACTION_BLOCK) for e, p in zip(episodes, phases)
            ]
            states = [data.state[data.offset[e] + s] for e, s in zip(episodes, steps)]
            images, latents, pending = [], [], []

            def flush(final: bool = False) -> None:
                nonlocal pending
                if not pending:
                    return
                frames = np.concatenate(pending)
                stop = len(frames) if final else len(frames) // batch * batch
                for i in range(0, stop, batch):
                    latents.append(encode_frames(teacher, frames[i : i + batch]))  # noqa: B023
                pending = [frames[stop:]] if stop < len(frames) else []

            for full, small in pool.map(_render_episode, states, chunksize=4):
                images.append(small)
                pending.append(full)
                if sum(len(p) for p in pending) >= 2 * batch:
                    flush()
            flush(final=True)
            path = out / f"shard-{index:03d}.npz"
            partial = out / f"shard-{index:03d}.part.npz"
            np.savez(
                partial,
                image=np.concatenate(images),
                latent=np.concatenate(latents).astype(np.float16),
                episode=np.repeat(episodes, [len(s) for s in steps]),
                step=np.concatenate(steps),
            )
            partial.rename(path)
            count = sum(len(s) for s in steps)
            print(
                f"shard {index + 1}/{len(shards)} frames {count} "
                f"{count / (time.time() - started):.0f} fps",
                flush=True,
            )
