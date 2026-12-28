from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from jepa_pusht.spec import EVAL_BUDGET, IMG_SIZE


SUCCESS_POS = 20.0
SUCCESS_ANGLE = np.pi / 9.0


@dataclass
class PushTState:
    agent: np.ndarray
    block: np.ndarray
    angle: float
    goal_block: np.ndarray
    goal_angle: float
    goal_agent: np.ndarray


class TinyPushT:
    def __init__(self, seed: int = 0, image_size: int = IMG_SIZE) -> None:
        self.rng = np.random.default_rng(seed)
        self.image_size = image_size
        self.world = 512.0
        self.state = self._sample_state()

    def _sample_state(self) -> PushTState:
        agent = self.rng.uniform(80.0, 430.0, size=2)
        block = self.rng.uniform(140.0, 370.0, size=2)
        angle = float(self.rng.uniform(-np.pi, np.pi))
        goal_block = self.rng.uniform(140.0, 370.0, size=2)
        goal_angle = float(self.rng.uniform(-np.pi, np.pi))
        goal_agent = goal_block + np.array([0.0, 60.0])
        return PushTState(agent, block, angle, goal_block, goal_angle, goal_agent)

    def reset(self, seed: int | None = None) -> dict[str, np.ndarray]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.state = self._sample_state()
        return self.observe()

    def observe(self) -> dict[str, np.ndarray]:
        return {
            "pixels": render_pusht(self.state, self.image_size, draw_goal=False),
            "goal": render_pusht(self._goal_state(), self.image_size, draw_goal=False),
            "state": self.vector(),
        }

    def _goal_state(self) -> PushTState:
        s = self.state
        return PushTState(
            agent=s.goal_agent.copy(),
            block=s.goal_block.copy(),
            angle=s.goal_angle,
            goal_block=s.goal_block.copy(),
            goal_angle=s.goal_angle,
            goal_agent=s.goal_agent.copy(),
        )

    def vector(self) -> np.ndarray:
        s = self.state
        return np.array(
            [s.agent[0], s.agent[1], s.block[0], s.block[1], s.angle, 0.0, 0.0],
            dtype=np.float32,
        )

    def success(self) -> bool:
        s = self.state
        pos = np.concatenate([s.agent - s.goal_agent, s.block - s.goal_block])
        pos_err = float(np.linalg.norm(pos))
        angle_err = abs(_wrap(s.angle - s.goal_angle))
        return pos_err < SUCCESS_POS and angle_err < SUCCESS_ANGLE

    def step(self, action: np.ndarray) -> dict[str, np.ndarray]:
        act = np.clip(np.asarray(action, dtype=np.float64).reshape(2), -1.0, 1.0)
        s = self.state
        s.agent = np.clip(s.agent + act * 18.0, 20.0, self.world - 20.0)
        delta = s.block - s.agent
        dist = float(np.linalg.norm(delta))
        if dist < 55.0:
            push = act * 12.0 * (1.0 - dist / 55.0)
            s.block = np.clip(s.block + push, 40.0, self.world - 40.0)
            s.angle = _wrap(s.angle + 0.04 * (act[0] - act[1]))
        return self.observe()


def _wrap(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def render_pusht(state: PushTState, size: int, draw_goal: bool = True) -> np.ndarray:
    image = np.full((size, size, 3), 245, dtype=np.uint8)
    scale = size / 512.0
    if draw_goal:
        _draw_tee(image, state.goal_block * scale, state.goal_angle, scale, (144, 238, 144))
    _draw_tee(image, state.block * scale, state.angle, scale, (119, 136, 153))
    _draw_circle(image, state.agent * scale, max(2, int(15 * scale)), (65, 105, 225))
    return image


def _draw_circle(image: np.ndarray, center: np.ndarray, radius: int, color: tuple[int, int, int]) -> None:
    h, w, _ = image.shape
    cy, cx = int(center[1]), int(center[0])
    for y in range(max(0, cy - radius), min(h, cy + radius + 1)):
        for x in range(max(0, cx - radius), min(w, cx + radius + 1)):
            if (x - cx) ** 2 + (y - cy) ** 2 <= radius ** 2:
                image[y, x] = color


def _draw_tee(
    image: np.ndarray,
    center: np.ndarray,
    angle: float,
    scale: float,
    color: tuple[int, int, int],
) -> None:
    bars = (
        (0.0, -20.0 * scale, 60.0 * scale, 15.0 * scale),
        (0.0, 20.0 * scale, 15.0 * scale, 40.0 * scale),
    )
    cos_a = float(np.cos(angle))
    sin_a = float(np.sin(angle))
    h, w, _ = image.shape
    radius = int(80 * scale) + 2
    cx, cy = float(center[0]), float(center[1])
    for y in range(max(0, int(cy) - radius), min(h, int(cy) + radius + 1)):
        for x in range(max(0, int(cx) - radius), min(w, int(cx) + radius + 1)):
            dx = x - cx
            dy = y - cy
            lx = cos_a * dx + sin_a * dy
            ly = -sin_a * dx + cos_a * dy
            for bx, by, hw, hh in bars:
                if abs(lx - bx) <= hw and abs(ly - by) <= hh:
                    image[y, x] = color
                    break


def rollout_closed_loop(
    env: TinyPushT,
    planner,
    budget: int = EVAL_BUDGET,
    seed: int = 0,
) -> dict[str, object]:
    obs = env.reset(seed=seed)
    success = env.success()
    steps = 0
    hashes: list[str] = []
    while steps < budget and not success:
        result = planner.plan(obs["pixels"], obs["goal"], seed=seed + steps)
        hashes.append(result.plan_sha256)
        actions = result.actions.astype(np.float32) / 32767.0
        for block in actions:
            for t in range(block.shape[0] // 2):
                obs = env.step(block[t * 2 : t * 2 + 2])
                steps += 1
                success = env.success()
                if success or steps >= budget:
                    break
            if success or steps >= budget:
                break
    return {
        "success": bool(success),
        "steps": steps,
        "plan_hashes": hashes,
        "diagnostic_env": "tiny-pusht",
    }
