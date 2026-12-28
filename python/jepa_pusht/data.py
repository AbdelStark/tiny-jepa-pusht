"""Verified expert transitions, demo-disjoint splits and ordered task identities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np

from jepa_pusht.acquisition import fetch_verified
from jepa_pusht.errors import fail
from jepa_pusht.provenance import (
    Ref,
    digest,
    read_json,
    ref,
    resolve_output,
    verify_ref,
    write_json,
)
from jepa_pusht.spec import TASK_COUNTS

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


LENGTHS = dict(zip(FILES, (18_693_888, 65_428_608, 149_480, 149_480, 149_480), strict=True))
SPLIT_DIGEST = "d8ba86923ee32b8b89592b7170b4014084c0088594f2aa5e970d73a3d9abfeba"
TASK_DIGESTS = {
    "official": "66e0916cf0e1bdba0dac7433d71ce8bde371c4794413ff86dd0078cc76b73ed7",
    "dev": "331bd440cbcb1c76be7029eb972bdee8bab9165a4eed32d4a0a9713a52abd503",
    "test": "9ed437309b949332c13a53d73d8b953bcb03e690f56afc5ca78ee22f367ba7f9",
}
SOURCES = [Ref(path=f"work/expert/{p}", sha256=h, size=LENGTHS[p]) for p, h in FILES.items()]


def download(root: str | Path) -> Path:
    root = Path(root)
    for name, h in FILES.items():
        fetch_verified(f"{BASE_URL}/{name}", resolve_output(root, name), h, LENGTHS[name])
    return root


@dataclass(frozen=True)
class Episodes:
    name: str
    episode: np.ndarray
    start: np.ndarray

    def __len__(self) -> int:
        return len(self.episode)

    def pairs(self) -> list[list[int]]:
        return cast(list[list[int]], np.column_stack((self.episode, self.start)).tolist())

    def validate(self, data: ExpertData) -> None:
        if (
            self.episode.dtype != np.int64
            or self.start.dtype != np.int64
            or self.episode.ndim != 1
            or self.start.shape != self.episode.shape
            or len(self) == 0
            or np.any(self.episode < 0)
            or np.any(self.episode >= len(data.length))
            or np.any(self.start < 0)
            or np.any(self.start >= data.length[self.episode] - GOAL_OFFSET)
            or len(np.unique(self.pairs(), axis=0)) != len(self)
        ):
            fail("E_DATA", "tasks")


class ExpertData:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        for key, source in zip(FILES, SOURCES, strict=True):
            verify_ref(resolve_output(self.root, key), source)
        self.length = np.fromfile(self.root / "episodes/ep_len.memmap", "<i8")
        self.offset = np.fromfile(self.root / "episodes/ep_offset.memmap", "<i8")
        self.demo = np.fromfile(self.root / "episodes/source_demo_id.memmap", "<i8")
        self.state = np.fromfile(self.root / "frames/state/observation.memmap", "<f4").reshape(
            -1, 7
        )
        self.action = np.fromfile(self.root / "frames/action.memmap", "<f4").reshape(-1, 2)
        self.validate_rows()
        if len(self.length) != 18685 or len(self.state) != 2336736:
            fail("E_DATA", "rows")
        demos = np.random.default_rng(SPLIT_SEED).permutation(np.unique(self.demo))
        self.test_demos = np.sort(demos[:N_TEST_DEMOS])
        self.dev_demos = np.sort(demos[N_TEST_DEMOS : N_TEST_DEMOS + N_DEV_DEMOS])
        self.train_demos = np.sort(demos[N_TEST_DEMOS + N_DEV_DEMOS :])
        record = self.split_record()
        if record["split_sha256"] != SPLIT_DIGEST:
            fail("E_INTEGRITY", "split")

    def validate_rows(self) -> None:
        n = len(self.length)
        if (
            not n
            or self.length.shape != (n,)
            or self.offset.shape != (n,)
            or self.demo.shape != (n,)
            or np.any(self.length <= 0)
            or np.any(self.demo < 0)
            or sum(map(int, self.length)) != len(self.state)
            or not np.array_equal(self.offset, self.length.cumsum() - self.length)
            or self.state.shape != (len(self.state), 7)
            or self.action.shape != (len(self.state), 2)
            or not np.isfinite(self.state).all()
        ):
            fail("E_DATA", "rows")
        finite = np.isfinite(self.action).all(1)
        finite[self.offset + self.length - 1] = True
        if not finite.all():
            fail("E_DATA", "action")

    def episodes_in(self, split: str) -> np.ndarray:
        if split not in ("train", "dev", "test"):
            fail("E_DATA", "split")
        return np.flatnonzero(np.isin(self.demo, getattr(self, split + "_demos")))

    def split_record(self) -> dict[str, Any]:
        groups = {s: getattr(self, s + "_demos").tolist() for s in ("train", "dev", "test")}
        if (
            not all(groups.values())
            or any(sorted(g) != g for g in groups.values())
            or sorted(x for group in groups.values() for x in group)
            != np.unique(self.demo).tolist()
        ):
            fail("E_DATA", "split")
        return {
            "schema": 1,
            "kind": "split",
            "groups": groups,
            "seed": SPLIT_SEED,
            "split_sha256": digest(groups),
        }

    def action_stats(
        self, scope: Literal["train", "teacher"] = "train"
    ) -> tuple[np.ndarray, np.ndarray]:
        if scope not in ("train", "teacher"):
            fail("E_CONFIG", "scaler")
        keep = (
            np.repeat(np.isin(self.demo, self.train_demos), self.length)
            if scope == "train"
            else np.ones(len(self.action), bool)
        )
        keep[self.offset + self.length - 1] = False
        actions = self.action[keep].astype(np.float64)
        if not len(actions) or not np.isfinite(actions).all():
            fail("E_NUMERIC", "action")
        mean = actions.mean(0)
        std = actions.std(0)
        qmean, qstd = np.rint(np.array([mean, std]) * 65536)
        if np.any(qstd <= 0) or np.any(
            np.abs(qmean) + np.floor(32767 * qstd / 8192 + 0.5) > 2**31 - 1
        ):
            fail("E_NUMERIC", "scaler")
        return mean, std

    def _valid_rows(self) -> tuple[np.ndarray, np.ndarray]:
        episode = np.repeat(np.arange(len(self.length)), self.length)
        step = np.arange(len(episode)) - self.offset[episode]
        valid = step < self.length[episode] - GOAL_OFFSET
        return episode[valid], step[valid]

    def _sample(self, split: str, n: int, seed: int) -> Episodes:
        episode, step = self._valid_rows()
        rows: int | np.ndarray
        if split == "official":
            rows = len(episode) - 1
            count = rows
        else:
            rows = np.flatnonzero(np.isin(episode, self.episodes_in(split)))
            count = len(rows)
        if (
            type(n) is not int
            or not 1 <= n <= count
            or type(seed) is not int
            or not 0 <= seed < 2**32
        ):
            fail("E_DATA", "sample")
        picked = np.sort(np.random.default_rng(seed).choice(rows, size=n, replace=False))
        result = Episodes(f"{split}-seed{seed}", episode[picked], step[picked])
        result.validate(self)
        return result

    def official_episodes(self, n: int = 50, seed: int = 42) -> Episodes:
        return self._sample("official", n, seed)

    def split_episodes(self, split: str, n: int, seed: int = 42) -> Episodes:
        if split == "official":
            fail("E_DATA", "split")
        return self._sample(split, n, seed)

    def selection(
        self, group: str, n: int | None = None
    ) -> tuple[Episodes, dict[str, Any], dict[str, Any]]:
        expected = TASK_COUNTS[group]
        tasks = self._sample(group, expected if n is None else n, 42)
        pairs = tasks.pairs()
        hashed = digest(pairs)
        if len(tasks) == expected and hashed != TASK_DIGESTS[group]:
            fail("E_INTEGRITY", "pairs")
        ordered = {
            "schema": 1,
            "kind": "tasks",
            "name": tasks.name,
            "split_sha256": SPLIT_DIGEST,
            "sample_seed": 42,
            "goal_offset": GOAL_OFFSET,
            "pairs": pairs,
            "pairs_sha256": hashed,
        }
        demos = {
            "schema": 1,
            "kind": "demos",
            "pairs_sha256": hashed,
            "ids": self.demo[tasks.episode].tolist(),
        }
        return tasks, ordered, demos

    def verify_records(self, work: Path, *, create: bool = False) -> list[Ref]:
        files = {"expert/split.json": self.split_record()}
        for name in TASK_COUNTS:
            _, pairs, demos = self.selection(name)
            files[f"tasks/{name}.json"] = pairs
            files[f"tasks/{name}-demos.json"] = demos
        refs = []
        for name, expected in files.items():
            path = resolve_output(work, name)
            if create and not path.exists():
                write_json(path, expected, replace=False)
            if digest(read_json(path)) != digest(expected):
                fail("E_INTEGRITY", "tasks")

            refs.append(ref(path, "work/" + name))
        return refs
