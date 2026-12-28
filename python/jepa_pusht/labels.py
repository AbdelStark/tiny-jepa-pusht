"""Stage 1: render expert frames and label them with teacher latents.

Every episode is subsampled at the action-block stride (5) from a random phase, giving
consecutive block-level frames. Shards are written atomically in shuffled episode order,
so the stage is resumable and any prefix of shards is an unbiased sample.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from jepa_pusht.augment import random_trajectory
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


def expert_shard(data: ExpertData, index: int) -> tuple[list[np.ndarray], dict]:
    """States to render, one array per trajectory, and the columns to store with them."""
    episodes, phases = plan_shards(data)[index]
    steps = [np.arange(p, data.length[e] - 1, ACTION_BLOCK) for e, p in zip(episodes, phases)]
    states = [data.state[data.offset[e] + s] for e, s in zip(episodes, steps)]
    return states, {
        "episode": np.repeat(episodes, [len(s) for s in steps]),
        "step": np.concatenate(steps),
    }


def augmented_shard(data: ExpertData, index: int) -> tuple[list[np.ndarray], dict]:
    """Randomly transformed training trajectories. Stores their action blocks too."""
    rng = np.random.default_rng([LABEL_SEED, index])
    pool = data.episodes_in("train")
    states, episodes, steps, blocks = [], [], [], []
    while len(states) < EPISODES_PER_SHARD:
        episode = rng.choice(pool)
        rows = slice(data.offset[episode], data.offset[episode] + data.length[episode])
        moved = random_trajectory(data.state[rows], data.action[rows], rng)
        if moved is None:
            continue
        state, action = moved
        step = np.arange(rng.integers(ACTION_BLOCK), len(state) - 1, ACTION_BLOCK)
        block = np.zeros((len(step), ACTION_BLOCK, 2), np.float32)
        for i, s in enumerate(step):
            if s + ACTION_BLOCK < len(state):
                block[i] = action[s : s + ACTION_BLOCK]
        states.append(state[step])
        episodes.append(np.full(len(step), episode))
        steps.append(step)
        blocks.append(block)
    columns = {"episode": episodes, "step": steps, "block": blocks}
    return states, {k: np.concatenate(v) for k, v in columns.items()}


def _render_and_encode(teacher, pool, states: list[np.ndarray], batch: int):
    from jepa_pusht.teacher import encode_frames

    images, latents, pending = [], [], np.empty((0, 224, 224, 3), np.uint8)
    for full, small in pool.map(_render_episode, states, chunksize=4):
        images.append(small)
        pending = np.concatenate([pending, full])
        while len(pending) >= batch:
            latents.append(encode_frames(teacher, pending[:batch]))
            pending = pending[batch:]
    if len(pending):
        latents.append(encode_frames(teacher, pending))
    return np.concatenate(images), np.concatenate(latents).astype(np.float16)


def build_labels(
    data: ExpertData,
    teacher_dir: str | Path,
    out_dir: str | Path,
    *,
    expert: int,
    augmented: int,
    render_workers: int = 2,
    batch: int = 16,
) -> None:
    """Write the first ``expert`` expert shards and ``augmented`` augmented shards."""
    from jepa_pusht.teacher import load_teacher

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    todo = [
        (path, make, index)
        for prefix, make, count in (
            ("expert", expert_shard, min(expert, len(plan_shards(data)))),
            ("augmented", augmented_shard, augmented),
        )
        for index in range(count)
        if not (path := out / f"{prefix}-{index:03d}.npz").exists()
    ]
    if not todo:
        return
    # Small batches stay in cache; one core is left over for the renderers.
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
    teacher = load_teacher(teacher_dir)
    with ProcessPoolExecutor(render_workers) as pool:
        for path, make, index in todo:
            started = time.time()
            states, columns = make(data, index)
            image, latent = _render_and_encode(teacher, pool, states, batch)
            partial = path.with_suffix(".part.npz")
            np.savez(partial, image=image, latent=latent, **columns)
            partial.rename(path)
            rate = len(image) / (time.time() - started)
            print(f"{path.stem}: {len(image)} frames, {rate:.0f}/s", flush=True)
