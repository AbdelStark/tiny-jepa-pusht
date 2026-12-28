"""Stage 3: closed-loop evaluation in the official simulator.

Runs `stable_worldmodel.World.evaluate` unchanged with LeWM's Push-T protocol: start from a
dataset state, reach the state 25 steps later, 50 environment steps, success when agent and
block are within 20 px (jointly) and the block angle within 20 degrees at any step.

One documented difference from upstream: start and goal images are rendered from the stored
states instead of read from the JPEG-compressed dataset frames.
"""

from __future__ import annotations

import contextlib
import io
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from jepa_pusht.data import GOAL_OFFSET, Episodes, ExpertData
from jepa_pusht.format import CemConfig, JepaFile
from jepa_pusht.metrics import summarize
from jepa_pusht.render import make_env, render_state, to_student
from jepa_pusht.spec import (
    ACTION_BLOCK,
    ACTION_DIM,
    CEM_ELITES,
    CEM_ITERS,
    CEM_SAMPLES,
    CEM_SEED,
    EVAL_BUDGET,
    HORIZON,
)  # fmt: skip

CALLABLES = [
    {"method": "_set_state", "args": {"state": {"value": "state"}}},
    {"method": "_set_goal_state", "args": {"goal_state": {"value": "goal_state"}}},
]


class RenderedDataset:
    """The slice of the swm dataset API that `World.evaluate` uses."""

    column_names = ["pixels", "state", "action", "proprio"]

    def __init__(self, data: ExpertData) -> None:
        self.data, self.env = data, make_env()

    def load_chunk(self, episodes, starts, ends) -> list[dict]:
        chunks = []
        for episode, start, end in zip(episodes, starts, ends):
            at = self.data.offset[episode]
            state = self.data.state[at + start : at + end]
            # Only the first and last frames are read by the evaluator.
            first, last = (render_state(self.env, s) for s in (state[0], state[-1]))
            pixels = np.stack([first, last]).transpose(0, 3, 1, 2)
            chunks.append(
                {
                    "pixels": torch.from_numpy(pixels),
                    "state": state.astype(np.float64),
                    "action": self.data.action[at + start : at + end],
                    "proprio": state[:, [0, 1, 5, 6]].astype(np.float64),
                }
            )
        return chunks


class StudentPolicy:
    """Runs the deployed Rust planner; replans every ``execute_blocks`` action blocks.

    A replan refines the unexecuted rest of the previous plan, so the horizon shrinks towards
    a fixed arrival time. When nothing is left, a new full-horizon plan starts.
    ``execute_blocks == HORIZON`` is LeWM's open-loop schedule.
    """

    def __init__(
        self,
        file: JepaFile,
        episodes: Episodes,
        *,
        cem: CemConfig | None = None,
        execute_blocks: int = 1,
        seed: int = CEM_SEED,
        workers: int = 4,
    ) -> None:
        from jepa_pusht.native import NativeModel

        self.model = NativeModel(file)
        self.episodes, self.cem, self.base_seed = episodes, cem, seed
        self.keep = execute_blocks * ACTION_BLOCK
        self.pool = ThreadPoolExecutor(workers)
        self.plan_ms: list[float] = []

    def set_env(self, env) -> None:
        self.env = env
        self.queue: list[list[np.ndarray]] = [[] for _ in range(env.num_envs)]
        self.rest: list[np.ndarray | None] = [None] * env.num_envs
        self.replans = 0

    def get_action(self, info: dict, **_) -> np.ndarray:
        dead = np.asarray(info.get("terminated", np.zeros(len(self.queue), bool)), bool).reshape(-1)
        todo = [i for i, q in enumerate(self.queue) if not q and not dead[i]]
        if todo:
            plans = self.pool.map(lambda i: self._plan(info, i), todo)
            for i, (normalized, actions, ms) in zip(todo, plans):
                self.queue[i] = list(actions[: self.keep])
                rest = normalized[self.keep * ACTION_DIM :]
                self.rest[i] = rest if len(rest) else None
                self.plan_ms.append(ms)
            self.replans += 1
        out = np.full((len(self.queue), 2), np.nan, np.float32)
        for i, q in enumerate(self.queue):
            if not dead[i]:
                out[i] = q.pop(0)
        return out

    def _plan(self, info: dict, i: int) -> tuple[np.ndarray, np.ndarray, float]:
        obs = to_student(np.asarray(info["pixels"][i][-1]))
        goal = to_student(np.asarray(info["goal"][i][-1]))
        # Seeds depend on the task, not on batch position, so subsets reproduce exactly.
        task = int(self.episodes.episode[i]) * 1000 + int(self.episodes.start[i])
        seed = (self.base_seed << 40) ^ (task << 8) ^ self.replans
        started = time.perf_counter()
        plan, actions = self.model.plan(obs, goal, seed, self.cem, self.rest[i])
        return plan.actions, actions, (time.perf_counter() - started) * 1e3


class ConstantPolicy:
    """Baseline that never moves; measures how many tasks start inside the tolerance."""

    plan_ms: list[float] = []

    def set_env(self, env) -> None:
        self.n = env.num_envs

    def get_action(self, info: dict, **_) -> np.ndarray:
        return np.zeros((self.n, 2), np.float32)


class ReplayPolicy(ConstantPolicy):
    """Replays the recorded actions: an upper reference and a check of the evaluator."""

    def __init__(self, data: ExpertData, episodes: Episodes) -> None:
        self.data, self.rows, self.t = data, data.offset[episodes.episode] + episodes.start, 0

    def get_action(self, info: dict, **_) -> np.ndarray:
        # The recorded plan is GOAL_OFFSET steps long; afterwards the pusher holds still.
        done = self.t >= GOAL_OFFSET
        action = self.data.action[self.rows + min(self.t, GOAL_OFFSET - 1)]
        self.t += 1
        return np.zeros_like(action) if done else action


def teacher_policy(teacher_dir, data: ExpertData, seed: int = CEM_SEED):
    """LeWM with the upstream CEM solver and policy classes, in bf16 on the CPU."""
    from stable_worldmodel.policy import PlanConfig, WorldModelPolicy
    from stable_worldmodel.solver import CEMSolver

    from jepa_pusht.teacher import load_teacher, normalize

    model = load_teacher(teacher_dir)

    class Bf16(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = model

        def get_cost(self, info, candidates):
            with torch.autocast("cpu", dtype=torch.bfloat16):
                return self.model.get_cost(info, candidates).float()

    class Scaler:
        mean, std = data.action_stats()

        def transform(self, x):
            return (x - self.mean) / self.std

        def inverse_transform(self, x):
            return (x * self.std + self.mean).astype(np.float32)

    solver = CEMSolver(
        Bf16(), num_samples=CEM_SAMPLES, n_steps=CEM_ITERS, topk=CEM_ELITES, seed=seed
    )
    image = {"pixels": normalize, "goal": normalize}
    policy = WorldModelPolicy(
        solver=solver,
        config=PlanConfig(horizon=HORIZON, receding_horizon=HORIZON, action_block=ACTION_BLOCK),
        process={"action": Scaler()},
        transform=image,
    )
    policy.plan_ms = []
    solve = solver.solve

    def timed(info, init_action=None):
        started = time.perf_counter()
        out = solve(info, init_action)
        count = len(next(iter(info.values())))
        policy.plan_ms += [(time.perf_counter() - started) * 1e3 / count] * count
        return out

    solver.solve = timed
    return policy


def evaluate(policy, data: ExpertData, episodes: Episodes) -> dict:
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        import stable_worldmodel as swm

        world = swm.World(
            "swm/PushT-v1",
            num_envs=len(episodes),
            image_shape=(224, 224),
            max_episode_steps=2 * EVAL_BUDGET,
        )
        world.set_policy(policy)
        started = time.time()
        result = world.evaluate(
            dataset=RenderedDataset(data),
            episodes_idx=episodes.episode.tolist(),
            start_steps=episodes.start.tolist(),
            goal_offset=GOAL_OFFSET,
            eval_budget=EVAL_BUDGET,
            callables=CALLABLES,
        )
        world.close()
    outcome = np.asarray(result["episode_successes"], bool)
    report = {"tasks": episodes.name, **summarize(outcome), "wall_seconds": time.time() - started}
    if policy.plan_ms:
        report["plan_ms_median"] = float(np.median(policy.plan_ms))
    report["outcomes"] = "".join("1" if o else "0" for o in outcome)
    return report


def evaluate_port(file: JepaFile, data: ExpertData, episodes: Episodes, workers: int = 4) -> dict:
    """The browser demo's closed loop: the same planner in the Rust simulator port.

    Used only to check that the port gives the same success rate as the official simulator.
    """
    from jepa_pusht.native import NativeModel, NativeSim

    model, size = NativeModel(file), file.header.img_size
    span = file.header.action_span

    def run(i: int) -> bool:
        sim, rest = NativeSim(), None
        at = data.offset[episodes.episode[i]] + episodes.start[i]
        start, goal = (data.state[r].astype(np.float64) for r in (at, at + GOAL_OFFSET))
        task = int(episodes.episode[i]) * 1000 + int(episodes.start[i])
        sim.set_state(start)
        frame, target = sim.render(start, size), sim.render(goal, size)
        for replan in range(EVAL_BUDGET // ACTION_BLOCK):
            seed = (CEM_SEED << 40) ^ (task << 8) ^ replan
            plan, actions = model.plan(frame, target, seed, warm=rest)
            rest = plan.actions[span:] if len(plan.actions) > span else None
            for action in actions[:ACTION_BLOCK]:
                sim.step(action)
                if sim.reached(goal):
                    return True
            frame = sim.render(sim.state, size)
        return False

    with ThreadPoolExecutor(workers) as pool:
        outcome = np.array(list(pool.map(run, range(len(episodes)))))
    return {
        "tasks": episodes.name,
        **summarize(outcome),
        "outcomes": "".join("1" if o else "0" for o in outcome),
    }
