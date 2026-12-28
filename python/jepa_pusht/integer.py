"""Independent integer reference. f64 matrix products are exact below the proven 2^38 bound."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from jepa_pusht.errors import fail
from jepa_pusht.fixedpoint import Wide, isqrt, round_div, round_shift, sat_action, sat_i16
from jepa_pusht.format import CemConfig, JepaFile, parse
from jepa_pusht.prng import XorShift64Star
from jepa_pusht.spec import PLAN_LEN, valid_cem

RGB = NDArray[np.uint8]
I16 = NDArray[np.int16]


def image_input(image: RGB) -> RGB:
    if not isinstance(image, np.ndarray) or image.shape != (64, 64, 3) or image.dtype != np.uint8:
        fail("E_INPUT", "image")
    return np.ascontiguousarray(image)


def latent_input(value: I16, dim: int) -> I16:
    if not isinstance(value, np.ndarray) or value.shape != (dim,) or value.dtype != np.int16:
        fail("E_INPUT", "latent")
    return np.require(value, requirements=["C", "A"])


def action_input(actions: I16, *, prefix: bool = False, batch: bool = False) -> I16:
    if not isinstance(actions, np.ndarray) or actions.dtype != np.int16:
        fail("E_INPUT", "actions")
    if batch:
        if actions.ndim != 2 or not 1 <= len(actions) <= 1024 or actions.shape[1] != PLAN_LEN:
            fail("E_INPUT", "plans")
    elif (
        actions.ndim != 1
        or not (2 if prefix else PLAN_LEN) <= actions.size <= PLAN_LEN
        or actions.size % 2
    ):
        fail("E_INPUT", "actions")
    if np.any(actions == -32768):
        fail("E_INPUT", "range")
    return np.require(actions, requirements=["C", "A"])


def budget(seed: int, cem: CemConfig | None, default: CemConfig) -> CemConfig:
    if type(seed) is not int or not 0 <= seed < 2**64:
        fail("E_INPUT", "seed")
    if cem is None:
        return default
    if (
        not isinstance(cem, CemConfig)
        or cem.min_std != default.min_std
        or not valid_cem(cem.samples, cem.elites, cem.iters, cem.init_std, cem.min_std)
    ):
        fail("E_INPUT", "cem")
    return cem


def plan_hash(actions: I16) -> str:
    return hashlib.sha256(action_input(actions).astype("<i2", copy=False).tobytes()).hexdigest()


@dataclass(frozen=True)
class Plan:
    actions: I16
    cost: int
    hash: str
    imagined: I16
    goal: I16


class IntegerModel:
    def __init__(self, file: JepaFile) -> None:
        self.file = parse(file.raw)
        self.header = self.file.header

    def _saturate(self, name: str, value: Wide) -> Wide:
        return sat_action(value) if name == "prop.fc1" else sat_i16(value)

    def _affine(self, name: str, x: Wide, relu: bool = False) -> Wide:
        f = self.file
        w = f[f"{name}.w"]
        weight = w.reshape(w.shape[0], -1)
        acc = (x.astype(np.float64) @ weight.T.astype(np.float64)).astype(np.int64)
        acc += f[f"{name}.b"]
        wide = round_shift(acc * f[f"{name}.mult"], int(f[f"{name}.shift"][0]))
        out = self._saturate(name, wide)
        return np.maximum(out, 0) if relu else out

    def _conv(self, name: str, x: Wide) -> Wide:
        padded = np.pad(x, ((0, 0), (1, 1), (1, 1)))
        windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(1, 2))[:, ::2, ::2]
        channels, height, width = windows.shape[:3]
        patches = windows.transpose(1, 2, 0, 3, 4).reshape(height * width, channels * 9)
        return self._affine(name, patches, relu=True).T.reshape(-1, height, width)

    def encode(self, image: RGB) -> I16:
        x = 2 * image_input(image).astype(np.int64).transpose(2, 0, 1) - 255
        for i in range(4):
            x = self._conv(f"enc.conv{i}", x)
        return self._affine("enc.fc", x.reshape(1, -1)).reshape(-1).astype(np.int16)

    def _predict(self, z: Wide, block: Wide) -> Wide:
        mult, shift = int(self.file["pred.act.mult"][0]), int(self.file["pred.act.shift"][0])
        converted = self._saturate("pred.act", round_shift(block * mult, shift))
        h = np.concatenate([z, converted], axis=1)
        h = self._affine("pred.fc0", h, relu=True)
        h = self._affine("pred.fc1", h, relu=True)
        return self._saturate("pred.add", z + self._affine("pred.fc2", h))

    def _rollout(self, start: Wide, plans: Wide) -> Wide:
        blocks = plans.reshape(len(plans), 5, 10)
        states = [np.repeat(start[None], len(plans), axis=0)]
        for t in range(5):
            states.append(self._predict(states[-1], blocks[:, t]))
        return np.stack(states, axis=1)

    def rollout(self, start: I16, plans: I16) -> I16:
        z = latent_input(start, self.header.latent_dim)
        actions = action_input(plans, batch=True)
        return self._rollout(z.astype(np.int64), actions.astype(np.int64)).astype(np.int16)

    def propose(self, z: I16, goal: I16) -> I16 | None:
        if not self.header.has_proposal:
            return None
        d = self.header.latent_dim
        pair = np.concatenate([latent_input(z, d), latent_input(goal, d)])
        h = self._affine("prop.fc0", pair[None].astype(np.int64), relu=True)
        return self._affine("prop.fc1", h).reshape(-1).astype(np.int16)

    def plan(self, observation: RGB, goal: RGB, seed: int, cem: CemConfig | None = None) -> Plan:
        cem = budget(seed, cem, self.header.cem)
        start, target = self.encode(observation), self.encode(goal)
        initial = self.propose(start, target)
        z = start.astype(np.int64)
        goal_wide = target.astype(np.int64)
        dim = self.header.plan_len
        rng = XorShift64Star(seed)
        mean = np.zeros(dim, dtype=np.int64) if initial is None else initial.astype(np.int64)
        std = np.full(dim, cem.init_std, dtype=np.int64)
        for _ in range(cem.iters):
            noise = rng.gaussian(np.tile(std, cem.samples - 1)).reshape(-1, dim)
            candidates = np.concatenate([mean[None], sat_action(mean + noise)])
            final = self._rollout(z, candidates)[:, -1]
            costs = ((final - goal_wide) ** 2).sum(axis=1)
            elites = candidates[np.lexsort((np.arange(cem.samples), costs))[: cem.elites]]
            mean = round_div(elites.sum(axis=0), cem.elites)
            variance = ((elites - mean) ** 2).sum(axis=0) // (cem.elites - 1)
            std = np.maximum(isqrt(variance), cem.min_std)
        imagined = self._rollout(z, mean[None])[0]
        cost = int(((imagined[-1] - goal_wide) ** 2).sum())
        actions = mean.astype(np.int16)
        return Plan(actions, cost, plan_hash(actions), imagined.astype(np.int16), target)

    def to_env_action(self, plan: I16) -> NDArray[np.float64]:
        q = action_input(plan, prefix=True).astype(np.int64).reshape(-1, 2)
        scaled = round_div(q * np.array(self.header.action_std_q16, dtype=np.int64), 8192)
        return (np.array(self.header.action_mean_q16, dtype=np.int64) + scaled).astype(
            np.float64
        ) / 65536.0
