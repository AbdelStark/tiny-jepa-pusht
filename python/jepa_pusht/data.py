"""Push-T expert data: pinned download, demo-level split, and evaluation episodes.

Only states and actions are downloaded (about 84 MB). Frames are re-rendered by the
simulator from the stored states, so the student trains on exactly the pixels it will
see at evaluation time and the 29 GB pixel file is never needed.
"""

from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = "JU9999/lewm_pusht_64px"
REVISION = "038d29b9b493319e094b16a65bda0340f8032201"
BASE_URL = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/tensordict"

FILES = {
    "frames/action.memmap": "db62c4b5317b53e1e256140146b512419a79f27f805f411637a18be8bcc18011",
    "frames/state/observation.memmap": "8a111cc5a53925c99a0b9ca813eb932a47664fa2c0c7309e7b84935afa3f2047",
    "episodes/ep_len.memmap": "b3ae3f91caaff47ed4066e80738f01ccb849b49855187b253360cd076daa8ef4",
    "episodes/ep_offset.memmap": "786c0dbea2cd84ad557372d3c7c19d217246c7cee3df25f9a140c803fe9b4ec7",
    "episodes/source_demo_id.memmap": "a6e81b9e2457f7d887b61fc28bd45e8e06b317b1093ad98cb9c9d3dc9145acfe",
}

GOAL_OFFSET = 25
SPLIT_SEED = 20260313
N_TEST_DEMOS = 19
N_DEV_DEMOS = 9


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 22):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_verified(url: str, dest: Path, sha256: str) -> Path:
    """Download ``url`` to ``dest`` unless a file with the pinned hash is already there."""
    if dest.exists() and sha256_file(dest) == sha256:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, partial)
    actual = sha256_file(partial)
    if actual != sha256:
        partial.unlink()
        raise RuntimeError(f"{url}: sha256 {actual}, expected {sha256}")
    partial.rename(dest)
    return dest


def download(root: str | Path) -> Path:
    root = Path(root)
    for name, digest in FILES.items():
        fetch_verified(f"{BASE_URL}/{name}", root / name, digest)
    return root


@dataclass(frozen=True)
class Episodes:
    """A set of (episode, start step) evaluation tasks. The goal is GOAL_OFFSET steps later."""

    name: str
    episode: np.ndarray
    start: np.ndarray

    def __len__(self) -> int:
        return len(self.episode)


class ExpertData:
    def __init__(self, root: str | Path) -> None:
        root = Path(root)
        self.length = np.fromfile(root / "episodes/ep_len.memmap", np.int64)
        self.offset = np.fromfile(root / "episodes/ep_offset.memmap", np.int64)
        self.demo = np.fromfile(root / "episodes/source_demo_id.memmap", np.int64)
        rows = int(self.length.sum())
        self.state = np.fromfile(root / "frames/state/observation.memmap", np.float32).reshape(
            rows, 7
        )
        self.action = np.fromfile(root / "frames/action.memmap", np.float32).reshape(rows, 2)

        demos = np.random.default_rng(SPLIT_SEED).permutation(np.unique(self.demo))
        self.test_demos = np.sort(demos[:N_TEST_DEMOS])
        self.dev_demos = np.sort(demos[N_TEST_DEMOS : N_TEST_DEMOS + N_DEV_DEMOS])
        self.train_demos = np.sort(demos[N_TEST_DEMOS + N_DEV_DEMOS :])

    def episodes_in(self, split: str) -> np.ndarray:
        demos = {
            "train": self.train_demos,
            "dev": self.dev_demos,
            "test": self.test_demos,
        }[split]
        return np.flatnonzero(np.isin(self.demo, demos))

    def action_stats(self) -> tuple[np.ndarray, np.ndarray]:
        """Mean/std over the whole dataset, as LeWM's StandardScaler computes them.

        Last-row actions are excluded: upstream stores NaN there and masks it out.
        """
        keep = np.ones(len(self.action), bool)
        keep[self.offset + self.length - 1] = False
        values = self.action[keep].astype(np.float64)
        return values.mean(0), values.std(0)

    def _valid_rows(self) -> tuple[np.ndarray, np.ndarray]:
        episode = np.repeat(np.arange(len(self.length)), self.length)
        step = np.arange(len(episode)) - self.offset[episode]
        valid = step <= self.length[episode] - GOAL_OFFSET - 1
        return episode[valid], step[valid]

    def official_episodes(self, n: int = 50, seed: int = 42) -> Episodes:
        """The exact tasks le-wm/eval.py draws: same RNG, same candidate rows, same order."""
        episode, step = self._valid_rows()
        picks = np.random.default_rng(seed).choice(len(episode) - 1, size=n, replace=False)
        picks = np.sort(picks)
        return Episodes(f"official-seed{seed}", episode[picks], step[picks])

    def split_episodes(self, split: str, n: int, seed: int = 42) -> Episodes:
        """Same candidate rows, restricted to the demos of one split.

        Draws are nested: the first k tasks are the same for every n >= k, so systems
        evaluated on different numbers of tasks can still be compared pairwise.
        """
        episode, step = self._valid_rows()
        rows = np.flatnonzero(np.isin(episode, self.episodes_in(split)))
        picks = np.random.default_rng(seed).permutation(rows)[:n]
        return Episodes(f"{split}-seed{seed}", episode[picks], step[picks])
