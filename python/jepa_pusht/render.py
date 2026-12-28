"""Render Push-T frames from states with the official simulator's own renderer."""

from __future__ import annotations

import warnings

import numpy as np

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
    env.agent.position = [float(v) for v in state[:2]]
    env.block.angle = float(state[4])
    env.block.position = [float(v) for v in state[2:4]]
    env.space.reindex_shapes_for_body(env.agent)
    env.space.reindex_shapes_for_body(env.block)
    return env.render()


def to_student(frame: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    """Area-downsample an RGB uint8 frame to the student's input resolution."""
    import cv2

    if frame.shape[0] == size and frame.shape[1] == size:
        return np.asarray(frame, dtype=np.uint8)
    return cv2.resize(np.asarray(frame, dtype=np.uint8), (size, size), interpolation=cv2.INTER_AREA)
