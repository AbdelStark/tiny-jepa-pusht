"""ctypes binding to the Rust cdylib: the same C ABI the browser uses."""

from __future__ import annotations

import ctypes as ct
import os
import sys
from pathlib import Path

import numpy as np

from jepa_pusht.format import CemConfig, JepaFile
from jepa_pusht.integer import Plan

_REPO = Path(__file__).resolve().parents[2]


def library_path() -> Path:
    if path := os.environ.get("JEPA_NATIVE_LIB"):
        return Path(path)
    name = {"darwin": "libjepa_pusht.dylib", "win32": "jepa_pusht.dll"}.get(
        sys.platform, "libjepa_pusht.so"
    )
    return _REPO / "rust" / "target" / "release" / name


def _load() -> ct.CDLL:
    path = library_path()
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run `make native`")
    lib = ct.CDLL(str(path))
    ptr = ct.c_void_p
    lib.jepa_open.argtypes, lib.jepa_open.restype = [ptr, ct.c_size_t], ptr
    lib.jepa_close.argtypes, lib.jepa_close.restype = [ptr], None
    lib.jepa_last_error.argtypes, lib.jepa_last_error.restype = [ptr, ct.c_size_t], ct.c_size_t
    lib.jepa_encode.argtypes, lib.jepa_encode.restype = [ptr] * 3, ct.c_int32
    lib.jepa_rollout.argtypes, lib.jepa_rollout.restype = [ptr, ptr, ptr, ct.c_size_t, ptr], None
    lib.jepa_plan.argtypes = [ptr] * 3 + [ct.c_uint64] + [ct.c_uint32] * 4
    lib.jepa_plan.argtypes += [ptr, ct.c_size_t] + [ptr] * 6
    lib.jepa_plan.restype = ct.c_int32
    return lib


class NativeModel:
    """Thread-safe planner handle. ctypes releases the GIL during each call."""

    def __init__(self, file: JepaFile) -> None:
        self.header = file.header
        self._lib = _load()
        raw = np.frombuffer(file.raw, np.uint8)
        self._handle = self._lib.jepa_open(raw.ctypes.data, len(raw))
        if not self._handle:
            raise ValueError(self._error())

    def __del__(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.jepa_close(self._handle)

    def _error(self) -> str:
        buffer = np.zeros(512, np.uint8)
        n = self._lib.jepa_last_error(buffer.ctypes.data, len(buffer))
        return buffer[:n].tobytes().decode()

    def _image(self, image: np.ndarray) -> np.ndarray:
        size = self.header.img_size
        if image.shape != (size, size, 3) or image.dtype != np.uint8:
            raise ValueError(f"expected a {size}x{size}x3 uint8 image")
        return np.ascontiguousarray(image)

    def encode(self, image: np.ndarray) -> np.ndarray:
        image = self._image(image)
        z = np.zeros(self.header.latent_dim, np.int16)
        if self._lib.jepa_encode(self._handle, image.ctypes.data, z.ctypes.data):
            raise RuntimeError(self._error())
        return z

    def rollout(self, start: np.ndarray, plan: np.ndarray) -> np.ndarray:
        start = np.ascontiguousarray(start, dtype=np.int16)
        plan = np.ascontiguousarray(plan, dtype=np.int16).reshape(-1)
        blocks = len(plan) // self.header.action_span
        out = np.zeros((blocks + 1, self.header.latent_dim), np.int16)
        self._lib.jepa_rollout(
            self._handle, start.ctypes.data, plan.ctypes.data, blocks, out.ctypes.data
        )
        return out

    def plan(
        self,
        observation: np.ndarray,
        goal: np.ndarray,
        seed: int,
        cem: CemConfig | None = None,
        warm: np.ndarray | None = None,
    ) -> tuple[Plan, np.ndarray]:
        """Returns the plan and its environment actions, shape (steps, 2)."""
        h = self.header
        cem = cem or h.cem
        observation, goal = self._image(observation), self._image(goal)
        warm = np.ascontiguousarray([] if warm is None else warm, dtype=np.int16)
        size = len(warm) or h.plan_len
        actions = np.zeros(size, np.int16)
        env_q16 = np.zeros(size, np.int32)
        imagined = np.zeros((size // h.action_span + 1, h.latent_dim), np.int16)
        goal_z = np.zeros(h.latent_dim, np.int16)
        digest = np.zeros(64, np.uint8)
        cost = np.zeros(1, np.int64)
        status = self._lib.jepa_plan(
            self._handle, observation.ctypes.data, goal.ctypes.data, seed,
            cem.samples, cem.elites, cem.iters, cem.init_std, warm.ctypes.data, len(warm),
            actions.ctypes.data, env_q16.ctypes.data, imagined.ctypes.data,
            goal_z.ctypes.data, digest.ctypes.data, cost.ctypes.data,
        )  # fmt: skip
        if status:
            raise RuntimeError(self._error())
        result = Plan(actions, int(cost[0]), digest.tobytes().decode(), imagined, goal_z)
        return result, env_q16.reshape(-1, 2) / 65536.0


class NativeSim:
    """The Push-T simulator that runs in the browser demo."""

    def __init__(self) -> None:
        self._lib = lib = _load()
        ptr = ct.c_void_p
        lib.sim_new.argtypes, lib.sim_new.restype = [], ptr
        lib.sim_free.argtypes, lib.sim_free.restype = [ptr], None
        lib.sim_set_state.argtypes, lib.sim_set_state.restype = [ptr, ptr], None
        lib.sim_get_state.argtypes, lib.sim_get_state.restype = [ptr, ptr], None
        lib.sim_step.argtypes, lib.sim_step.restype = [ptr, ct.c_double, ct.c_double], None
        lib.sim_render.argtypes, lib.sim_render.restype = [ptr, ct.c_size_t, ptr], None
        lib.sim_success.argtypes, lib.sim_success.restype = [ptr, ptr], ct.c_int32
        self._sim = lib.sim_new()

    def __del__(self) -> None:
        if getattr(self, "_sim", None):
            self._lib.sim_free(self._sim)

    def set_state(self, state: np.ndarray) -> None:
        state = np.ascontiguousarray(state, np.float64)
        self._lib.sim_set_state(self._sim, state.ctypes.data)

    def step(self, action: np.ndarray) -> None:
        self._lib.sim_step(self._sim, float(action[0]), float(action[1]))

    @property
    def state(self) -> np.ndarray:
        out = np.zeros(7)
        self._lib.sim_get_state(self._sim, out.ctypes.data)
        return out

    def reached(self, goal: np.ndarray) -> bool:
        goal, state = np.ascontiguousarray(goal, np.float64), self.state
        return self._lib.sim_success(state.ctypes.data, goal.ctypes.data) == 1

    def render(self, state: np.ndarray, size: int) -> np.ndarray:
        state = np.ascontiguousarray(state, np.float64)
        out = np.zeros((size, size, 3), np.uint8)
        self._lib.sim_render(state.ctypes.data, size, out.ctypes.data)
        return out
