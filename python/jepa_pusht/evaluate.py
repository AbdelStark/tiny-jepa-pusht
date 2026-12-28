"""Closed-loop control on rerendered stored endpoints with the pinned evaluation loop."""

from __future__ import annotations

import argparse
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np
import torch

from jepa_pusht.data import GOAL_OFFSET, Episodes, ExpertData
from jepa_pusht.errors import ExecutionError, fail, on_exit
from jepa_pusht.format import CemConfig, JepaFile
from jepa_pusht.metrics import ResultRecord, by_demo, summarize, timings
from jepa_pusht.native import NativeModel
from jepa_pusht.pipeline import Stage, progress
from jepa_pusht.provenance import Ref, digest
from jepa_pusht.records import PROTOCOL
from jepa_pusht.render import make_env, render_state, to_student
from jepa_pusht.spec import (
    ACTION_BLOCK,
    CEM_ELITES,
    CEM_ITERS,
    CEM_SAMPLES,
    CEM_SEED,
    EVAL_BUDGET,
    HORIZON,
)

CALLABLES: list[dict[str, Any]] = [
    {"method": "_set_state", "args": {"state": {"value": "state"}}},
    {"method": "_set_goal_state", "args": {"goal_state": {"value": "goal_state"}}},
]


class RenderedDataset:
    column_names = ["pixels", "state", "action", "proprio"]

    def __init__(self, data: ExpertData) -> None:
        self.data, self.env = data, make_env()  # type: ignore[no-untyped-call]

    def load_chunk(
        self, episodes: np.ndarray, starts: np.ndarray, ends: np.ndarray
    ) -> list[dict[str, Any]]:
        if not np.array_equal(ends, starts + GOAL_OFFSET + 1):
            fail("E_EVAL", "ends")
        tasks = Episodes("chunk", episodes, starts)
        tasks.validate(self.data)
        chunks = []
        for episode, start, end in zip(episodes, starts, ends, strict=True):
            at = self.data.offset[episode]
            state = self.data.state[at + start : at + end].astype(np.float64)
            pixels = np.stack([render_state(self.env, s) for s in (state[0], state[-1])])
            chunks.append(
                {
                    "pixels": torch.from_numpy(pixels).permute(0, 3, 1, 2),
                    "state": state,
                    "action": self.data.action[at + start : at + end],
                    "proprio": state[:, [0, 1, 5, 6]],
                }
            )
        return chunks


def task_seed(base: int, episode: int, start: int, replan: int) -> int:
    if (
        any(type(x) is not int for x in (base, episode, start, replan))
        or not 0 <= base < 2**24
        or not 0 <= start < 1000
        or episode < 0
        or not 0 <= replan < 256
        or episode * 1000 + start >= 2**32
    ):
        fail("E_INPUT", "task_seed")
    return (base << 40) ^ ((episode * 1000 + start) << 8) ^ replan


def _dead(info: dict[str, Any], n: int) -> np.ndarray:
    dead = np.asarray(info.get("terminated", np.zeros(n, bool)))
    if dead.shape not in ((n,), (n, 1)) or not np.isin(dead, [0, 1]).all():
        fail("E_EVAL", "mask")
    return dead.astype(bool).reshape(n)


class StudentPolicy:
    timing_unit = "plan"

    def __init__(
        self,
        file: JepaFile,
        episodes: Episodes,
        *,
        cem: CemConfig | None = None,
        execute_blocks: int = HORIZON,
        seed: int = CEM_SEED,
        workers: int = 4,
    ) -> None:
        if (
            type(execute_blocks) is not int
            or not 1 <= execute_blocks <= HORIZON
            or type(workers) is not int
            or not 1 <= workers <= 32
            or not len(episodes)
        ):
            fail("E_INPUT", "planner")
        self.seeds = [task_seed(seed, e, s, 0) for e, s in episodes.pairs()]
        if len(set(self.seeds)) != len(episodes):
            fail("E_INPUT", "tasks")
        self.keep, self.cem = execute_blocks * ACTION_BLOCK, cem
        self.model = NativeModel(file)
        try:
            self.pool = ThreadPoolExecutor(workers)
        except BaseException:
            self.model.close()
            raise
        self.plan_ms: list[float] = []
        self.sizes: list[int] = []

    def close(self) -> None:
        with on_exit(self.model.close):
            self.pool.shutdown(wait=True, cancel_futures=True)

    def set_env(self, env: Any) -> None:
        if env.num_envs != len(self.seeds):
            fail("E_EVAL", "tasks")
        self.queue: list[deque[np.ndarray]] = [deque() for _ in self.seeds]
        self.replans = [0] * len(self.seeds)
        self.plan_ms.clear()
        self.sizes.clear()

    def get_action(self, info: dict[str, Any], **_: Any) -> np.ndarray:
        dead = _dead(info, len(self.queue))
        todo = [i for i, q in enumerate(self.queue) if not q and not dead[i]]
        results = self.pool.map(lambda i: self._plan(info, i), todo)
        for i, (actions, ms) in zip(todo, results, strict=True):
            if actions.shape != (HORIZON * ACTION_BLOCK, 2) or not np.isfinite(actions).all():
                fail("E_EVAL", "plan")
            self.queue[i].extend(actions[: self.keep])
            self.replans[i] += 1
            self.plan_ms.append(ms)
            self.sizes.append(1)
        out = np.zeros((len(self.queue), 2), np.float32)
        for i, q in enumerate(self.queue):
            if not dead[i]:
                out[i] = q.popleft()
        return out

    def _plan(self, info: dict[str, Any], i: int) -> tuple[np.ndarray, float]:
        obs = to_student(np.asarray(info["pixels"][i][-1]))
        goal = to_student(np.asarray(info["goal"][i][-1]))
        if self.replans[i] >= 256:
            fail("E_EVAL", "replan")
        started = time.perf_counter()
        _, actions = self.model.plan(obs, goal, self.seeds[i] ^ self.replans[i], self.cem)
        return actions, (time.perf_counter() - started) * 1e3


class ConstantPolicy:
    """The two zero coordinates can still allow motion during settling."""

    timing_unit = None

    def set_env(self, env: Any) -> None:
        self.n = env.num_envs

    def get_action(self, info: dict[str, Any], **_: Any) -> np.ndarray:
        return np.zeros((self.n, 2), np.float32)


def teacher_policy(teacher_dir: Path, data: ExpertData, seed: int = CEM_SEED) -> Any:
    from stable_worldmodel.policy import PlanConfig, WorldModelPolicy  # type: ignore[import-untyped]
    from stable_worldmodel.solver import CEMSolver  # type: ignore[import-untyped]

    from jepa_pusht.teacher import load_teacher, normalize

    model = load_teacher(teacher_dir)

    class Bf16(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model: Any = model

        @torch.inference_mode()
        def get_cost(self, info: Any, candidates: torch.Tensor) -> torch.Tensor:
            with torch.autocast("cpu", dtype=torch.bfloat16):
                cost: torch.Tensor = self.model.get_cost(info, candidates).float()
            if cost.shape != candidates.shape[:2] or not torch.isfinite(cost).all():
                fail("E_EVAL", "cost")
            return cost

    class Scaler:
        mean, std = data.action_stats("teacher")

        def transform(self, x: np.ndarray) -> np.ndarray:
            return np.asarray((x - self.mean) / self.std)

        def inverse_transform(self, x: np.ndarray) -> np.ndarray:
            return np.asarray(x * self.std + self.mean, dtype=np.float32)

    class TimedSolver(CEMSolver):  # type: ignore[misc]
        def solve(self, info_dict: dict[str, Any], init_action: Any = None) -> Any:
            started = time.perf_counter()
            out = super().solve(info_dict, init_action)
            policy.plan_ms.append((time.perf_counter() - started) * 1e3)
            policy.sizes.append(len(info_dict["pixels"]))
            return out

    solver = TimedSolver(
        Bf16().eval(),
        batch_size=1,
        num_samples=CEM_SAMPLES,
        n_steps=CEM_ITERS,
        topk=CEM_ELITES,
        seed=seed,
        var_scale=1,
        device="cpu",
    )
    policy = WorldModelPolicy(
        solver=solver,
        config=PlanConfig(
            horizon=HORIZON, receding_horizon=HORIZON, action_block=ACTION_BLOCK, warm_start=False
        ),
        process={"action": Scaler()},
        transform={"pixels": normalize, "goal": normalize},
    )
    policy.plan_ms, policy.sizes, policy.timing_unit = [], [], "batch"
    return policy


def _world(n: int) -> Any:
    import stable_worldmodel as swm  # type: ignore[import-untyped]

    class World(swm.World):  # type: ignore[misc]
        def reset(self, *, seed: Any = None, options: Any = None) -> None:
            super().reset(seed=[42] * self.num_envs if seed is None else seed, options=options)

        def _get_actions(self) -> np.ndarray:
            dead = _dead(self.infos, self.num_envs)
            actions: np.ndarray = super()._get_actions()
            if (
                actions.shape != (self.num_envs, 2)
                or actions.dtype != np.float32
                or not np.isfinite(actions[~dead]).all()
            ):
                fail("E_EVAL", "actions")
            return actions

    return World(
        "swm/PushT-v1", num_envs=n, image_shape=(224, 224), max_episode_steps=2 * EVAL_BUDGET
    )


def evaluate(policy: Any, data: ExpertData, episodes: Episodes) -> ResultRecord:
    try:
        with ExitStack() as stack:
            if callable(getattr(policy, "close", None)):
                stack.enter_context(on_exit(policy.close))
            episodes.validate(data)
            world = _world(len(episodes))
            stack.enter_context(on_exit(world.close))
            for env in world.envs.envs:
                for hook in CALLABLES:
                    if not callable(getattr(env.unwrapped, hook["method"], None)):
                        fail("E_EVAL", "state_hooks")
            world.set_policy(policy)
            dataset = RenderedDataset(data)
            stack.enter_context(on_exit(dataset.env.close))
            started = time.perf_counter()
            result = world.evaluate(
                dataset=dataset,
                episodes_idx=episodes.episode.tolist(),
                start_steps=episodes.start.tolist(),
                goal_offset=GOAL_OFFSET,
                eval_budget=EVAL_BUDGET,
                callables=CALLABLES,
                reset_mode="wait",
            )
            elapsed = time.perf_counter() - started
            outcome = np.asarray(result["episode_successes"])
            if outcome.shape != (len(episodes),) or outcome.dtype != np.bool_:
                fail("E_EVAL", "outcomes")
            unit = getattr(policy, "timing_unit", None)
            plans = timings(unit, policy.sizes, policy.plan_ms) if unit else None
            pairs = episodes.pairs()
            progress("task", len(episodes), len(episodes), "completed evaluation batch")
            return ResultRecord(
                {
                    "schema": 1,
                    "kind": "result",
                    "protocol": PROTOCOL,
                    "tasks": episodes.name.removesuffix("-seed42"),
                    "pairs_sha256": digest(pairs),
                    "split_sha256": data.split_record()["split_sha256"],
                    **summarize(outcome),
                    "wall_seconds": elapsed,
                    "by_demo": by_demo(data.demo[episodes.episode].tolist(), outcome),
                    "outcomes": "".join("1" if o else "0" for o in outcome),
                    "plans": plans,
                },
                pairs,
            )
    except Exception as error:
        if isinstance(error, ExecutionError) and error.code == "E_EVAL":
            raise
        raise ExecutionError("E_EVAL", "simulation") from error


def run_stage(args: argparse.Namespace, stage: Stage) -> list[Ref]:
    from jepa_pusht.results import run_evaluation

    return run_evaluation(args, stage)
