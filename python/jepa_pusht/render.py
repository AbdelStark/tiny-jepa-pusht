"""Render Push-T frames from states with the official simulator's own renderer."""

from __future__ import annotations

import warnings

import numpy as np

from jepa_pusht.errors import fail
from jepa_pusht.spec import IMG_SIZE


def make_env():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from stable_worldmodel.envs.pusht.env import PushT
    env = PushT()
    env.reset(seed=0)
    return env


def render_state(env, state: np.ndarray) -> np.ndarray:
    """224x224 RGB frame at ``state``, without advancing the physics."""
    if (
        not isinstance(state, np.ndarray)
        or state.shape != (7,)
        or state.dtype not in (np.float32, np.float64)
        or not np.isfinite(state).all()
    ):
        fail("E_INPUT", "state")
    env.agent.position = [float(v) for v in state[:2]]
    env.block.angle = float(state[4])
    env.block.position = [float(v) for v in state[2:4]]
    env.space.reindex_shapes_for_body(env.agent)
    env.space.reindex_shapes_for_body(env.block)
    image = env.render()
    if image.shape != (224, 224, 3) or image.dtype != np.uint8:
        fail("E_INPUT", "renderer")
    return image


def to_student(frame: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    """Area-downsample an RGB uint8 frame to the student's input resolution."""
    import cv2

    if (
        not isinstance(frame, np.ndarray)
        or size != IMG_SIZE
        or frame.dtype != np.uint8
        or frame.shape not in ((64, 64, 3), (224, 224, 3))
    ):
        fail("E_INPUT", "frame")
    if frame.shape[0] == size and frame.shape[1] == size:
        return np.asarray(frame, dtype=np.uint8)
    return cv2.resize(np.asarray(frame, dtype=np.uint8), (size, size), interpolation=cv2.INTER_AREA)
