"""New Push-T trajectories from old ones, by symmetry.

Every human demonstration is replayed 101 times from one start state, so the expert data holds
few distinct scenes. Away from the walls, Push-T dynamics commute with rotations, translations
and mirror images of the whole scene, and the T block is its own mirror image. Transforming the
states and actions of a trajectory therefore gives another valid trajectory. The images and
teacher latents are computed from the transformed states, not transformed themselves.
"""

from __future__ import annotations

import numpy as np

CENTER = 256.0
MAX_SHIFT = 120.0
BLOCK_BOUNDS = (12.0, 499.0)  # the wall faces are at 7 and 504
AGENT_BOUNDS = (25.0, 486.0)
CORNERS = np.array(
    [(-60, 0), (60, 0), (60, 30), (-60, 30), (-15, 120), (15, 120)], dtype=np.float64
)


def block_corners(state: np.ndarray) -> np.ndarray:
    """World coordinates (N, 6, 2) of the block outline for states (N, 7)."""
    cos, sin = np.cos(state[:, 4, None]), np.sin(state[:, 4, None])
    x, y = CORNERS.T
    return np.stack(
        [state[:, 2, None] + cos * x - sin * y, state[:, 3, None] + sin * x + cos * y], axis=-1
    )


def transform(
    state: np.ndarray, action: np.ndarray, angle: float, mirror: bool, shift: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Mirror in x, then rotate about the arena centre, then translate."""
    cos, sin = np.cos(angle), np.sin(angle)
    matrix = np.array([[cos, -sin], [sin, cos]]) @ np.diag([-1.0 if mirror else 1.0, 1.0])
    out = state.astype(np.float64)
    for at in (0, 2):
        out[:, at : at + 2] = (out[:, at : at + 2] - CENTER) @ matrix.T + CENTER + shift
    out[:, 4] = ((-out[:, 4] if mirror else out[:, 4]) + angle) % (2 * np.pi)
    out[:, 5:7] = out[:, 5:7] @ matrix.T
    return out, action.astype(np.float64) @ matrix.T


def _inside(points: np.ndarray, bounds: tuple[float, float]) -> bool:
    return bool(points.min() > bounds[0] and points.max() < bounds[1])


def random_trajectory(
    state: np.ndarray, action: np.ndarray, rng: np.random.Generator, tries: int = 50
) -> tuple[np.ndarray, np.ndarray] | None:
    """A random transform of a trajectory that stays clear of the walls, or None."""
    for _ in range(tries):
        new_state, new_action = transform(
            state,
            action,
            rng.uniform(0, 2 * np.pi),
            bool(rng.integers(2)),
            rng.uniform(-MAX_SHIFT, MAX_SHIFT, 2),
        )
        if (
            _inside(block_corners(new_state), BLOCK_BOUNDS)
            and _inside(new_state[:, :2], AGENT_BOUNDS)
            and np.nanmax(np.abs(new_action)) <= 1.0
        ):
            return new_state, new_action
    return None
