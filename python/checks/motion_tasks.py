"""Regenerate the two motion samples from the pinned expert data."""

from __future__ import annotations

import hashlib
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from jepa_pusht import motion
from jepa_pusht.cli import configure_cpu
from jepa_pusht.data import Episodes, ExpertData
from jepa_pusht.evaluate import _dead, evaluate
from jepa_pusht.provenance import digest, resolve_output, resolve_root
from jepa_pusht.records import exact, require
from jepa_pusht.render import make_env, render_state, to_student


def used_episodes(data: ExpertData) -> set[int]:
    return {e for group in ("dev", "official", "test") for e, _ in data.selection(group)[0].pairs()}


def draw(data: ExpertData, demos: np.ndarray, count: int, seed: int) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    used = used_episodes(data)
    pairs = []
    for demo in demos:
        eligible = [
            e for e in np.flatnonzero((data.length > 25) & (data.demo == demo)) if e not in used
        ]
        for e in rng.choice(eligible, count, replace=False):
            pairs.append([int(e), int(rng.integers(data.length[e] - 25))])
    return sorted(pairs)


def screen(root: Path) -> None:
    from jepa_pusht.train import LabelSet

    configure_cpu(1)
    work = resolve_output(root, "work")
    data = ExpertData(resolve_output(work, "expert"))
    data.verify_records(work)
    labels = LabelSet(data, resolve_output(work, "labels"), 36)
    expected = motion.study(root)["reserve"]["pairs"]

    def rgb(x: np.ndarray) -> bytes:
        return hashlib.sha256(x.tobytes()).digest()

    def pose(x: np.ndarray) -> bytes:
        return x[:5].tobytes()

    images = set(map(rgb, labels.image))
    states = set(map(pose, data.state[data.offset[labels.episode] + labels.step]))
    with closing(make_env()) as env:

        def endpoints(ep: int, step: int) -> tuple[set[bytes], set[bytes]]:
            at = data.offset[ep] + step
            pair = data.state[[at, at + 25]]
            return {rgb(to_student(render_state(env, s))) for s in pair}, set(map(pose, pair))

        others = [data.selection(k)[0].pairs() for k in ("dev", "official", "test")]
        others.append(draw(data, data.dev_demos, 30, 20261227))
        for group in others:
            for e, start in group:
                im, ps = endpoints(e, start)
                images.update(im)
                states.update(ps)
        rng = np.random.default_rng(20261229)
        pairs = []
        changes = 0
        for e, start in draw(data, data.test_demos, 50, 20261228):
            im, ps = endpoints(e, start)
            if (
                len(im) != 2
                or len(ps) != 2
                or not images.isdisjoint(im)
                or not states.isdisjoint(ps)
            ):
                changes += 1
                for new in rng.permutation(data.length[e] - 25):
                    im, ps = endpoints(e, int(new))
                    if (
                        len(im) == 2
                        and len(ps) == 2
                        and images.isdisjoint(im)
                        and states.isdisjoint(ps)
                    ):
                        start = int(new)
                        break
                else:
                    raise ValueError("No unused endpoint pair in selected episode")
            images.update(im)
            states.update(ps)
            pairs.append([e, start])
    exact([changes, pairs], [20, expected], "screened_pairs")
    print("Matched all 950 starts after 20 substitutions.")


class Witness:
    """Replay only the controls used for construction, outside the measured policies."""

    def __init__(self, actions: np.ndarray) -> None:
        self.actions = actions

    def set_env(self, world: Any) -> None:
        exact(world.num_envs, len(self.actions), "witness")
        self.step = 0

    def get_action(self, info: dict[str, Any], **_: Any) -> np.ndarray:
        out = np.zeros((len(self.actions), 2), np.float32)
        live = ~_dead(info, len(out))
        if self.step < 25:
            out[live] = self.actions[live, self.step]
        self.step += 1
        return out


def push(rng: np.random.Generator, env: Any, x: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    for _ in range(24):
        delta = x[2:4] + rng.normal(0, 32, 2) - x[:2]
        direction = delta / max(np.linalg.norm(delta), 1.0)
        drive = np.clip((delta + rng.uniform(40, 115) * direction) / (40.75 * 15.0), -0.7, 0.7)
        bend = rng.normal(size=2) * 0.08
        follow = rng.normal(size=2) * 0.13
        blocks = np.stack([drive + bend, drive, drive - bend, follow, follow * 0.4])
        actions = np.repeat(blocks, 5, axis=0).clip(-0.82, 0.82).astype(np.float32)
        env.reset(seed=42)
        env._set_state(x.copy())
        env._set_goal_state(x.copy())
        states = np.array([x] + [env.step(t)[0]["state"] for t in actions])
        y = states[-1]
        if (states[:, :2] < 16).any() or (states[:, :2] > 496).any():
            continue
        if (y[2:4] < 64).any() or (y[2:4] > 448).any():
            continue
        dt = np.linalg.norm(x[2:4] - y[2:4])
        dr = abs((x[4] - y[4] + np.pi) % (2 * np.pi) - np.pi)
        if dt >= 40 or dr >= 2 * np.pi / 9:
            return states, actions
    return None


def stress(data: ExpertData, study: dict[str, Any]) -> tuple[SimpleNamespace, Episodes]:
    used = used_episodes(data) | {e for e, _ in study["reserve"]["pairs"]}
    rng = np.random.default_rng(746326)
    cases = []
    with closing(make_env()) as env:
        for demo in data.test_demos:
            eligible = [
                e for e in np.flatnonzero((data.demo == demo) & (data.length > 25)) if e not in used
            ]
            count = 0
            for e in rng.permutation(eligible):
                for _ in range(12):
                    start = int(rng.integers(data.length[e] - 25))
                    x = data.state[data.offset[e] + start].astype(float)
                    if (x[:2] < 18).any() or (x[:2] > 494).any():
                        continue
                    result = push(rng, env, x)
                    if result is not None:
                        cases.append(([int(e), start], *result))
                        count += 1
                        break
                if count == 10:
                    break
            exact(count, 10, "stress_count")
    cases.sort(key=lambda c: c[0])
    pairs = [p for p, _, _ in cases]
    exact(pairs, study["stress"]["pairs"], "stress_sources")
    states = np.stack([s for _, s, _ in cases])
    controls = np.stack([a for _, _, a in cases])
    # The evaluator seeds these synthetic episodes by sorted index, not original episode ID.
    n = len(pairs)
    synthetic = SimpleNamespace(
        split_record=lambda: dict(split_sha256=digest(pairs)),
        offset=np.arange(n) * 26,
        length=np.full(n, 26),
        demo=data.demo[np.array(pairs)[:, 0]],
        state=states.reshape(-1, 7),
        action=np.zeros((n * 26, 2), np.float32),
    )
    tasks = Episodes("stress", np.arange(n), np.zeros(n, np.int64))
    result = evaluate(Witness(controls), synthetic, tasks)
    require(result["outcomes"] == "1" * n, "reachability", "E_EVAL")
    print("Construction replay reached all 190 goals.", flush=True)
    synthetic.controls = controls
    return synthetic, tasks


if __name__ == "__main__":
    screen(resolve_root(Path.cwd()))
