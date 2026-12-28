"""Owned native model and simulator handles. No machine-learning imports."""

from __future__ import annotations

import ctypes as ct
import os
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import NoReturn, Self

import numpy as np
from numpy.typing import NDArray

from jepa_pusht.errors import MESSAGES, ExecutionError, fail
from jepa_pusht.format import CemConfig, Header, JepaFile, parse
from jepa_pusht.integer import (
    I16,
    RGB,
    Plan,
    action_input,
    budget,
    image_input,
    latent_input,
    plan_hash,
)

F64 = NDArray[np.float64]


def library_path() -> Path:
    override = os.environ.get("JEPA_NATIVE_LIB")
    if override is not None:
        path = Path(override)
        if not path.is_absolute():
            fail("E_CONFIG", "JEPA_NATIVE_LIB")
    else:
        root = Path(__file__).resolve().parents[2]
        if (
            not (root / "rust/Cargo.toml").is_file()
            or not (root / "python/pyproject.toml").is_file()
        ):
            fail("E_DEPENDENCY", "JEPA_NATIVE_LIB")
        name = {"darwin": "libjepa_pusht.dylib", "win32": "jepa_pusht.dll"}.get(
            sys.platform, "libjepa_pusht.so"
        )
        path = root / "rust/target/release" / name
    if not path.is_file() or path.is_symlink():
        fail("E_DEPENDENCY", "native")
    return path.resolve()


def _load() -> ct.CDLL:
    try:
        lib = ct.CDLL(str(library_path()))
        p, n, u, i, d = ct.c_void_p, ct.c_size_t, ct.c_uint32, ct.c_int32, ct.c_double
        lib.jepa_alloc.argtypes, lib.jepa_alloc.restype = [n], p
        lib.jepa_dealloc.argtypes, lib.jepa_dealloc.restype = [p, n], None
        lib.jepa_open.argtypes, lib.jepa_open.restype = [p, n], p
        lib.jepa_close.argtypes, lib.jepa_close.restype = [p], None
        lib.jepa_info.argtypes, lib.jepa_info.restype = [p, u], u
        lib.jepa_last_error.argtypes, lib.jepa_last_error.restype = [p, n], n
        lib.jepa_encode.argtypes, lib.jepa_encode.restype = [p] * 3, i
        lib.jepa_rollout.argtypes, lib.jepa_rollout.restype = [p, p, p, n, p], None
        lib.jepa_plan.argtypes, lib.jepa_plan.restype = (
            [p] * 3 + [ct.c_uint64] + [u] * 4 + [p] * 6,
            i,
        )
        lib.sim_new.argtypes, lib.sim_new.restype = [], p
        lib.sim_free.argtypes, lib.sim_free.restype = [p], None
        lib.sim_set_state.argtypes, lib.sim_set_state.restype = [p, p], None
        lib.sim_get_state.argtypes, lib.sim_get_state.restype = [p, p], None
        lib.sim_step.argtypes, lib.sim_step.restype = [p, d, d], None
        lib.sim_render.argtypes, lib.sim_render.restype = [p, n, p], None
        lib.sim_success.argtypes, lib.sim_success.restype = [p, p], i
        return lib
    except (OSError, AttributeError) as error:
        raise ExecutionError("E_DEPENDENCY", "native") from error


def _error(lib: ct.CDLL) -> NoReturn:
    buffer = ct.create_string_buffer(512)
    length = lib.jepa_last_error(buffer, len(buffer))
    code = buffer.raw[:length].decode("utf-8", errors="ignore").partition(" ")[0]
    fail(code if code in MESSAGES else "E_INTERNAL", "native")


class _Owned:
    """Closing prevents new borrows before waiting for calls that released the GIL."""

    def __init__(
        self, lib: ct.CDLL, handle: int, free: Callable[[int], None], *, shared: bool
    ) -> None:
        self._lib = lib
        self._free = free
        self._shared = shared
        self._lock = threading.Condition()
        self._active = 0
        self._closing = False
        self._handle = handle

    @contextmanager
    def _borrow(self) -> Iterator[int]:
        with self._lock:
            if self._closing or not self._handle:
                fail("E_CLOSED", "native")
            if self._active and not self._shared:
                fail("E_BUSY", "simulator")
            self._active += 1
        try:
            yield self._handle
        finally:
            with self._lock:
                self._active -= 1
                self._lock.notify_all()

    def close(self) -> None:
        with self._lock:
            self._closing = True
            self._lock.notify_all()
            self._lock.wait_for(lambda: self._active == 0)
            if self._handle:
                self._free(self._handle)
                self._handle = 0

    def __enter__(self) -> Self:
        with self._lock:
            if self._closing:
                fail("E_CLOSED", "native")
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def __del__(self) -> None:
        if getattr(self, "_handle", None):
            self.close()


class NativeModel(_Owned):
    def __init__(self, file: JepaFile) -> None:
        h = parse(file.raw).header
        if file.header != h:
            fail("E_INTEGRITY", "header")
        lib = _load()
        raw = np.frombuffer(file.raw, np.uint8)
        handle = lib.jepa_open(raw.ctypes.data, len(raw))
        if not handle:
            _error(lib)
        super().__init__(lib, handle, lib.jepa_close, shared=True)
        self._header = h
        expected = (
            h.img_size,
            h.latent_dim,
            h.action_span,
            h.horizon,
            h.cem.samples,
            h.cem.elites,
            h.cem.iters,
            h.cem.init_std,
            h.cem.min_std,
            int(h.is_smoke),
            int(h.has_proposal),
            len(raw),
        )
        if any(lib.jepa_info(handle, i) != v for i, v in enumerate(expected)):
            self.close()
            fail("E_INTEGRITY", "native_header")

    @property
    def header(self) -> Header:
        return self._header

    def encode(self, image: RGB) -> I16:
        with self._borrow() as handle:
            image = image_input(image)
            z = np.empty(self.header.latent_dim, np.int16)
            if self._lib.jepa_encode(handle, image.ctypes.data, z.ctypes.data):
                _error(self._lib)
            return z

    def rollout(self, start: I16, plan: I16) -> I16:
        with self._borrow() as handle:
            h = self.header
            start = latent_input(start, h.latent_dim)
            plan = action_input(plan)
            out = np.empty((h.horizon + 1, h.latent_dim), np.int16)
            self._lib.jepa_rollout(
                handle, start.ctypes.data, plan.ctypes.data, h.horizon, out.ctypes.data
            )
            return out

    def plan(
        self, observation: RGB, goal: RGB, seed: int, cem: CemConfig | None = None
    ) -> tuple[Plan, F64]:
        with self._borrow() as handle:
            h = self.header
            config = budget(seed, cem, h.cem)
            observation, goal = image_input(observation), image_input(goal)
            actions = np.empty(h.plan_len, np.int16)
            env_q16 = np.empty(h.plan_len, np.int32)
            imagined = np.empty((h.horizon + 1, h.latent_dim), np.int16)
            goal_z = np.empty(h.latent_dim, np.int16)
            digest = np.empty(64, np.uint8)
            cost = np.empty(1, np.int64)
            status = self._lib.jepa_plan(
                handle,
                observation.ctypes.data,
                goal.ctypes.data,
                seed,
                config.samples,
                config.elites,
                config.iters,
                config.init_std,
                actions.ctypes.data,
                env_q16.ctypes.data,
                imagined.ctypes.data,
                goal_z.ctypes.data,
                digest.ctypes.data,
                cost.ctypes.data,
            )
            if status:
                _error(self._lib)
            expected = plan_hash(actions)
            if digest.tobytes() != expected.encode("ascii") or int(cost[0]) != int(
                np.square(imagined[-1].astype(np.int64) - goal_z).sum()
            ):
                fail("E_PARITY", "native")
            result = Plan(actions, int(cost[0]), expected, imagined, goal_z)
            return result, env_q16.astype(np.float64).reshape(-1, 2) / 65536.0


def _state(value: F64, length: int = 7) -> F64:
    if (
        not isinstance(value, np.ndarray)
        or value.dtype != np.float64
        or value.shape != (length,)
        or not np.isfinite(value).all()
    ):
        fail("E_INPUT", "simulator")
    return np.require(value, requirements=["C", "A"])


class NativeSim(_Owned):
    """Single-owner simulator used by the static demo."""

    def __init__(self) -> None:
        lib = _load()
        sim = lib.sim_new()
        if not sim:
            fail("E_LIMIT", "simulator")
        super().__init__(lib, sim, lib.sim_free, shared=False)

    def set_state(self, state: F64) -> None:
        with self._borrow() as sim:
            state = _state(state)
            self._lib.sim_set_state(sim, state.ctypes.data)

    def step(self, action: F64) -> None:
        with self._borrow() as sim:
            action = _state(action, 2)
            self._lib.sim_step(sim, float(action[0]), float(action[1]))

    @property
    def state(self) -> F64:
        with self._borrow() as sim:
            out = np.empty(7, np.float64)
            self._lib.sim_get_state(sim, out.ctypes.data)
            return _state(out)

    def render(self, state: F64, size: int) -> RGB:
        with self._borrow():
            if type(size) is not int or size not in (64, 224):
                fail("E_INPUT", "side")
            state = _state(state)
            out = np.empty((size, size, 3), np.uint8)
            self._lib.sim_render(state.ctypes.data, size, out.ctypes.data)
            return out

    def success(self, state: F64, goal: F64) -> bool:
        with self._borrow():
            state, goal = _state(state), _state(goal)
            return bool(self._lib.sim_success(state.ctypes.data, goal.ctypes.data))
