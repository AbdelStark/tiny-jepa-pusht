from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from jepa_pusht.fixedpoint import (
    pixel_to_act,
    relu,
    requantize,
    round_div,
    sat_action,
    sat_i16,
)
from jepa_pusht.format import JepaModel
from jepa_pusht.prng import XorShift64Star
from jepa_pusht.sha256 import sha256_hex
from jepa_pusht.spec import (
    ACTION_MAX,
    ACTION_MIN,
    IN_CHANNELS,
    IRWIN_HALL_MEAN,
    IRWIN_HALL_N,
    IRWIN_HALL_STD,
    MIN_STD,
)


def plan_hash(actions: np.ndarray) -> str:
    flat = np.asarray(actions, dtype="<i2").reshape(-1)
    return sha256_hex(flat.tobytes())


def _i32(model: JepaModel, name: str) -> np.ndarray:
    return np.asarray(model.tensor(name), dtype=np.int32)


def _scalar_i32(model: JepaModel, name: str) -> int:
    return int(np.asarray(model.tensor(name)).reshape(-1)[0])


def conv2d_i16(
    inp: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    multiplier: int,
    shift: int,
    stride: int,
    pad: int,
    apply_relu: bool,
) -> np.ndarray:
    in_c, in_h, in_w = inp.shape
    out_c, w_in, kh, kw = weight.shape
    if w_in != in_c:
        raise ValueError("conv channel mismatch")
    out_h = (in_h + 2 * pad - kh) // stride + 1
    out_w = (in_w + 2 * pad - kw) // stride + 1
    out = np.zeros((out_c, out_h, out_w), dtype=np.int32)
    for oc in range(out_c):
        for oh in range(out_h):
            for ow in range(out_w):
                acc = int(bias[oc])
                for ic in range(in_c):
                    for ky in range(kh):
                        ih = oh * stride + ky - pad
                        if ih < 0 or ih >= in_h:
                            continue
                        for kx in range(kw):
                            iw = ow * stride + kx - pad
                            if iw < 0 or iw >= in_w:
                                continue
                            acc += int(weight[oc, ic, ky, kx]) * int(inp[ic, ih, iw])
                value = requantize(acc, multiplier, shift)
                out[oc, oh, ow] = relu(value) if apply_relu else value
    return out


def linear_i16(
    inp: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    multiplier: int,
    shift: int,
    apply_relu: bool,
) -> np.ndarray:
    out_f, in_f = weight.shape
    if inp.shape[0] != in_f:
        raise ValueError("linear shape mismatch")
    out = np.zeros(out_f, dtype=np.int32)
    for o in range(out_f):
        acc = int(bias[o])
        for i in range(in_f):
            acc += int(weight[o, i]) * int(inp[i])
        value = requantize(acc, multiplier, shift)
        out[o] = relu(value) if apply_relu else value
    return out


def global_avg_pool(feat: np.ndarray) -> np.ndarray:
    channels, height, width = feat.shape
    denom = height * width
    out = np.zeros(channels, dtype=np.int32)
    for c in range(channels):
        total = int(feat[c].sum())
        out[c] = sat_i16(round_div(total, denom))
    return out


def image_to_chw(image: np.ndarray, img_size: int) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[0] == IN_CHANNELS and arr.shape[1] == img_size:
        chw = arr
    elif arr.ndim == 3 and arr.shape[2] == IN_CHANNELS:
        if arr.shape[0] != img_size or arr.shape[1] != img_size:
            raise ValueError("unexpected image size")
        chw = np.transpose(arr, (2, 0, 1))
    else:
        raise ValueError("image must be HxWx3 or 3xHxW")
    out = np.zeros((IN_CHANNELS, img_size, img_size), dtype=np.int32)
    for c in range(IN_CHANNELS):
        for y in range(img_size):
            for x in range(img_size):
                out[c, y, x] = pixel_to_act(int(chw[c, y, x]))
    return out


@dataclass
class PlanResult:
    actions: np.ndarray
    costs: list[int]
    best_cost: int
    plan_sha256: str
    imagined: np.ndarray
    goal_latent: np.ndarray
    start_latent: np.ndarray


class IntegerWorldModel:
    def __init__(self, model: JepaModel) -> None:
        self.model = model
        self.header = model.header

    def encode(self, image: np.ndarray) -> np.ndarray:
        feat = image_to_chw(image, self.header.img_size)
        for index in range(4):
            feat = conv2d_i16(
                feat,
                np.asarray(self.model.tensor(f"enc.conv{index}.w"), dtype=np.int32),
                _i32(self.model, f"enc.conv{index}.b"),
                _scalar_i32(self.model, f"enc.conv{index}.mult"),
                _scalar_i32(self.model, f"enc.conv{index}.shift"),
                stride=2,
                pad=1,
                apply_relu=True,
            )
        pooled = global_avg_pool(feat)
        return linear_i16(
            pooled,
            np.asarray(self.model.tensor("enc.fc.w"), dtype=np.int32),
            _i32(self.model, "enc.fc.b"),
            _scalar_i32(self.model, "enc.fc.mult"),
            _scalar_i32(self.model, "enc.fc.shift"),
            apply_relu=False,
        )

    def _action_features(self, action_block: np.ndarray) -> np.ndarray:
        flat = np.asarray(action_block, dtype=np.int32).reshape(-1)
        if flat.size != self.header.action_span:
            raise ValueError("action block has wrong length")
        out = np.zeros(flat.size, dtype=np.int32)
        for i, value in enumerate(flat):
            out[i] = sat_i16(int(value))
        return out

    def predict(self, latent: np.ndarray, action_block: np.ndarray) -> np.ndarray:
        z = np.asarray(latent, dtype=np.int32).reshape(-1)
        action = self._action_features(action_block)
        hidden = np.concatenate([z, action])
        hidden = linear_i16(
            hidden,
            np.asarray(self.model.tensor("pred.fc0.w"), dtype=np.int32),
            _i32(self.model, "pred.fc0.b"),
            _scalar_i32(self.model, "pred.fc0.mult"),
            _scalar_i32(self.model, "pred.fc0.shift"),
            apply_relu=True,
        )
        hidden = linear_i16(
            hidden,
            np.asarray(self.model.tensor("pred.fc1.w"), dtype=np.int32),
            _i32(self.model, "pred.fc1.b"),
            _scalar_i32(self.model, "pred.fc1.mult"),
            _scalar_i32(self.model, "pred.fc1.shift"),
            apply_relu=True,
        )
        delta = linear_i16(
            hidden,
            np.asarray(self.model.tensor("pred.fc2.w"), dtype=np.int32),
            _i32(self.model, "pred.fc2.b"),
            _scalar_i32(self.model, "pred.fc2.mult"),
            _scalar_i32(self.model, "pred.fc2.shift"),
            apply_relu=False,
        )
        out = np.zeros(self.header.latent_dim, dtype=np.int32)
        for i in range(self.header.latent_dim):
            out[i] = sat_i16(int(z[i]) + int(delta[i]))
        return out

    def propose(self, latent: np.ndarray, goal: np.ndarray) -> np.ndarray | None:
        if not self.header.has_proposal:
            return None
        hidden = np.concatenate(
            [
                np.asarray(latent, dtype=np.int32).reshape(-1),
                np.asarray(goal, dtype=np.int32).reshape(-1),
            ]
        )
        hidden = linear_i16(
            hidden,
            np.asarray(self.model.tensor("prop.fc0.w"), dtype=np.int32),
            _i32(self.model, "prop.fc0.b"),
            _scalar_i32(self.model, "prop.fc0.mult"),
            _scalar_i32(self.model, "prop.fc0.shift"),
            apply_relu=True,
        )
        raw = linear_i16(
            hidden,
            np.asarray(self.model.tensor("prop.fc1.w"), dtype=np.int32),
            _i32(self.model, "prop.fc1.b"),
            _scalar_i32(self.model, "prop.fc1.mult"),
            _scalar_i32(self.model, "prop.fc1.shift"),
            apply_relu=False,
        )
        out = np.zeros(self.header.horizon * self.header.action_span, dtype=np.int32)
        for i in range(out.size):
            out[i] = sat_action(int(raw[i]))
        return out.reshape(self.header.horizon, self.header.action_span)

    def rollout(self, latent: np.ndarray, actions: np.ndarray) -> np.ndarray:
        plan = np.asarray(actions, dtype=np.int32).reshape(
            self.header.horizon, self.header.action_span
        )
        states = np.zeros((self.header.horizon + 1, self.header.latent_dim), dtype=np.int32)
        states[0] = np.asarray(latent, dtype=np.int32).reshape(-1)
        for t in range(self.header.horizon):
            states[t + 1] = self.predict(states[t], plan[t])
        return states

    def cost(self, latent: np.ndarray, goal: np.ndarray) -> int:
        total = 0
        for i in range(self.header.latent_dim):
            diff = int(latent[i]) - int(goal[i])
            total += diff * diff
        return total


class IntegerPlanner:
    def __init__(self, model: JepaModel) -> None:
        self.world = IntegerWorldModel(model)
        self.header = model.header

    def plan(
        self,
        observation: np.ndarray,
        goal: np.ndarray,
        seed: int | None = None,
    ) -> PlanResult:
        header = self.header
        start = self.world.encode(observation)
        goal_z = self.world.encode(goal)
        rng = XorShift64Star(header.cem_seed if seed is None else seed)
        dim = header.horizon * header.action_span
        mean = np.zeros(dim, dtype=np.int32)
        std = np.full(dim, 16384, dtype=np.int32)
        proposal = self.world.propose(start, goal_z)
        if proposal is not None:
            mean = proposal.reshape(-1).astype(np.int32)

        best_cost: int | None = None
        best_plan = np.zeros((header.horizon, header.action_span), dtype=np.int32)
        costs_trace: list[int] = []

        for _ in range(header.cem_iters):
            candidates = np.zeros((header.cem_samples, dim), dtype=np.int32)
            costs = np.zeros(header.cem_samples, dtype=np.int64)
            for sample in range(header.cem_samples):
                for d in range(dim):
                    candidates[sample, d] = _sample_action(rng, int(mean[d]), int(std[d]))
                plan = candidates[sample].reshape(header.horizon, header.action_span)
                imagined = self.world.rollout(start, plan)
                costs[sample] = self.world.cost(imagined[-1], goal_z)
                cost_i = int(costs[sample])
                if best_cost is None or cost_i < best_cost:
                    best_cost = cost_i
                    best_plan = plan.copy()
            order = sorted(range(header.cem_samples), key=lambda i: (int(costs[i]), i))
            elites = order[: header.cem_elites]
            costs_trace.append(int(costs[elites[0]]))
            for d in range(dim):
                total = 0
                for elite in elites:
                    total += int(candidates[elite, d])
                mean[d] = sat_action(round_div(total, header.cem_elites))
                var_acc = 0
                for elite in elites:
                    diff = int(candidates[elite, d]) - int(mean[d])
                    var_acc += diff * diff
                variance = var_acc // header.cem_elites
                std[d] = max(isqrt_std(variance), MIN_STD)

        if best_cost is None:
            raise RuntimeError("CEM produced no candidates")
        imagined = self.world.rollout(start, best_plan)
        actions_i16 = best_plan.astype(np.int16)
        return PlanResult(
            actions=actions_i16,
            costs=costs_trace,
            best_cost=int(best_cost),
            plan_sha256=plan_hash(actions_i16),
            imagined=imagined,
            goal_latent=goal_z,
            start_latent=start,
        )


def isqrt_std(variance: int) -> int:
    from jepa_pusht.fixedpoint import isqrt

    return isqrt(variance)


def _sample_action(rng: XorShift64Star, mean: int, std: int) -> int:
    total = 0
    for _ in range(IRWIN_HALL_N):
        total += rng.next_u16()
    centered = total - IRWIN_HALL_MEAN
    noise = round_div(int(std) * centered, IRWIN_HALL_STD)
    return sat_action(mean + noise)


def actions_to_float(actions: np.ndarray) -> np.ndarray:
    return np.asarray(actions, dtype=np.float32) / 32767.0


def clip_unit(actions: np.ndarray) -> np.ndarray:
    return np.clip(actions, -1.0, 1.0)
