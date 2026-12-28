"""Integer reference implementation in NumPy.

This is the executable specification: short, vectorized, and independent of the Rust
kernels it is tested against. Matrix products run in float64 BLAS, which is exact here
because every accumulator is below 2^39 (see `fixedpoint.rs`) and doubles hold 2^53.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from jepa_pusht.fixedpoint import isqrt, requantize, round_div, sat_action, sat_i16
from jepa_pusht.format import CemConfig, JepaFile
from jepa_pusht.prng import XorShift64Star


def plan_hash(actions: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(actions, dtype="<i2").tobytes()).hexdigest()


@dataclass(frozen=True)
class Plan:
    actions: np.ndarray
    cost: int
    hash: str
    imagined: np.ndarray
    goal: np.ndarray


class IntegerModel:
    def __init__(self, file: JepaFile) -> None:
        self.file = file
        self.header = file.header

    def _affine(self, name: str, x: np.ndarray, relu: bool = False) -> np.ndarray:
        """x: (N, fan_in) integers -> (N, outputs) in i16 range."""
        f = self.file
        weight = f[f"{name}.w"].reshape(f[f"{name}.w"].shape[0], -1)
        acc = (x.astype(np.float64) @ weight.T.astype(np.float64)).astype(np.int64)
        out = requantize(acc + f[f"{name}.b"], f[f"{name}.mult"], int(f[f"{name}.shift"][0]))
        return np.maximum(out, 0) if relu else out

    def _conv(self, name: str, x: np.ndarray) -> np.ndarray:
        """3x3, stride 2, zero padding 1, ReLU on a CHW map."""
        padded = np.pad(x, ((0, 0), (1, 1), (1, 1)))
        windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(1, 2))[:, ::2, ::2]
        channels, height, width = windows.shape[:3]
        patches = windows.transpose(1, 2, 0, 3, 4).reshape(height * width, channels * 9)
        return self._affine(name, patches, relu=True).T.reshape(-1, height, width)

    def encode(self, image: np.ndarray) -> np.ndarray:
        size = self.header.img_size
        if image.shape != (size, size, 3) or image.dtype != np.uint8:
            raise ValueError(f"expected a {size}x{size}x3 uint8 image")
        x = 2 * image.astype(np.int64).transpose(2, 0, 1) - 255
        for i in range(4):
            x = self._conv(f"enc.conv{i}", x)
        return self._affine("enc.fc", x.reshape(1, -1))[0]

    def predict(self, z: np.ndarray, block: np.ndarray) -> np.ndarray:
        """z: (N, latent), block: (N, action span) -> next z."""
        mult, shift = int(self.file["pred.act.mult"][0]), int(self.file["pred.act.shift"][0])
        h = np.concatenate([z, requantize(block, mult, shift)], axis=1)
        h = self._affine("pred.fc0", h, relu=True)
        h = self._affine("pred.fc1", h, relu=True)
        return sat_i16(z + self._affine("pred.fc2", h))

    def rollout(self, start: np.ndarray, plans: np.ndarray) -> np.ndarray:
        """start: (latent,), plans: (N, plan_len) -> (N, horizon + 1, latent)."""
        blocks = plans.reshape(len(plans), -1, self.header.action_span)
        states = [np.repeat(start[None], len(plans), axis=0)]
        for t in range(blocks.shape[1]):
            states.append(self.predict(states[-1], blocks[:, t]))
        return np.stack(states, axis=1)

    def propose(self, z: np.ndarray, goal: np.ndarray) -> np.ndarray | None:
        if not self.header.has_proposal:
            return None
        h = self._affine("prop.fc0", np.concatenate([z, goal])[None], relu=True)
        return sat_action(self._affine("prop.fc1", h)[0])

    def plan(
        self,
        observation: np.ndarray,
        goal: np.ndarray,
        seed: int,
        cem: CemConfig | None = None,
        warm: np.ndarray | None = None,
    ) -> Plan:
        """``warm`` is an initial mean whose length sets the horizon; see `planner.rs`."""
        cem = cem or self.header.cem
        start, target = self.encode(observation), self.encode(goal)
        rng = XorShift64Star(seed)
        mean = self.propose(start, target) if warm is None else sat_action(np.int64(warm))
        if mean is None:
            mean = np.zeros(self.header.plan_len, dtype=np.int64)
        dim = len(mean)
        std = np.full(dim, cem.init_std, dtype=np.int64)
        for _ in range(cem.iters):
            noise = rng.gaussian(np.tile(std, cem.samples - 1)).reshape(-1, dim)
            candidates = np.concatenate([mean[None], sat_action(mean + noise)])
            final = self.rollout(start, candidates)[:, -1]
            costs = ((final - target) ** 2).sum(axis=1)
            elites = candidates[np.lexsort((np.arange(cem.samples), costs))[: cem.elites]]
            mean = round_div(elites.sum(axis=0), cem.elites)
            variance = ((elites - mean) ** 2).sum(axis=0) // (cem.elites - 1)
            std = np.maximum(isqrt(variance), cem.min_std)
        imagined = self.rollout(start, mean[None])[0]
        cost = int(((imagined[-1] - target) ** 2).sum())
        return Plan(mean.astype(np.int16), cost, plan_hash(mean), imagined, target)

    def to_env_action(self, plan: np.ndarray) -> np.ndarray:
        """Normalized plan -> environment actions (steps, 2) as floats."""
        q = np.asarray(plan, dtype=np.int64).reshape(-1, 2)
        scaled = round_div(q * np.array(self.header.action_std_q16), 8192)
        return (np.array(self.header.action_mean_q16) + scaled) / 65536.0
