from __future__ import annotations

import math

import numpy as np

from jepa_pusht.format import JepaHeader, TensorRecord
from jepa_pusht.spec import DTYPE_I4, DTYPE_I8, DTYPE_I32, FLAG_INT4


def qmax_for(bits: int) -> int:
    if bits == 8:
        return 127
    if bits == 4:
        return 7
    raise ValueError("bits must be 4 or 8")


def choose_multiplier_shift(real_multiplier: float) -> tuple[int, int]:
    if real_multiplier <= 0.0 or not math.isfinite(real_multiplier):
        return 0, 0
    shift = 0
    scaled = real_multiplier
    while scaled < 0.5 and shift < 31:
        scaled *= 2.0
        shift += 1
    while scaled >= 1.0 and shift > -30:
        scaled /= 2.0
        shift -= 1
    multiplier = int(round(scaled * (1 << 31)))
    if multiplier == (1 << 31):
        multiplier //= 2
        shift -= 1
    total_shift = 31 + shift
    if total_shift < 0:
        multiplier <<= -total_shift
        total_shift = 0
    if total_shift > 62:
        total_shift = 62
    return int(multiplier), int(total_shift)


def quantize_symmetric(weight: np.ndarray, bits: int) -> tuple[np.ndarray, float]:
    qmax = qmax_for(bits)
    max_abs = float(np.max(np.abs(weight))) if weight.size else 0.0
    scale = max_abs / qmax if max_abs > 0.0 else 1.0
    quantized = np.clip(np.round(weight / scale), -qmax, qmax).astype(np.int8)
    return quantized, scale


def fake_quant_weight(weight, bits: int):
    import torch

    qmax = qmax_for(bits)
    max_abs = weight.detach().abs().max().clamp_min(1e-8)
    scale = max_abs / qmax
    quantized = torch.clamp(torch.round(weight / scale), -qmax, qmax)
    return weight + (quantized * scale - weight).detach()


def activation_scale(max_abs: float) -> float:
    if max_abs <= 0.0:
        return 1.0 / 256.0
    return max_abs / 32767.0


def layer_records(
    prefix: str,
    weight: np.ndarray,
    bias: np.ndarray,
    in_scale: float,
    out_scale: float,
    bits: int,
) -> tuple[list[TensorRecord], float]:
    quantized, w_scale = quantize_symmetric(weight.astype(np.float64), bits)
    dtype = DTYPE_I4 if bits == 4 else DTYPE_I8
    bias_scale = w_scale * in_scale
    bias_q = np.round(bias.astype(np.float64) / bias_scale).astype(np.int32)
    real_mult = (w_scale * in_scale) / out_scale
    multiplier, shift = choose_multiplier_shift(real_mult)
    records = [
        TensorRecord(f"{prefix}.w", dtype, quantized.shape, quantized),
        TensorRecord(f"{prefix}.b", DTYPE_I32, bias_q.shape, bias_q),
        TensorRecord(
            f"{prefix}.mult",
            DTYPE_I32,
            (1,),
            np.array([multiplier], dtype=np.int32),
        ),
        TensorRecord(
            f"{prefix}.shift",
            DTYPE_I32,
            (1,),
            np.array([shift], dtype=np.int32),
        ),
    ]
    return records, out_scale


def flags_for(bits: int, has_proposal: bool, smoke: bool) -> int:
    from jepa_pusht.spec import FLAG_PROPOSAL, FLAG_SMOKE

    flags = 0
    if bits == 4:
        flags |= FLAG_INT4
    if has_proposal:
        flags |= FLAG_PROPOSAL
    if smoke:
        flags |= FLAG_SMOKE
    return flags


def make_header(
    *,
    flags: int,
    img_size: int,
    latent_dim: int,
    action_dim: int,
    action_block: int,
    horizon: int,
    cem_samples: int,
    cem_elites: int,
    cem_iters: int,
    cem_seed: int,
    pred_hidden: int,
    prop_hidden: int,
    channels: tuple[int, int, int, int],
) -> JepaHeader:
    return JepaHeader(
        flags=flags,
        img_size=img_size,
        latent_dim=latent_dim,
        action_dim=action_dim,
        action_block=action_block,
        horizon=horizon,
        cem_samples=cem_samples,
        cem_elites=cem_elites,
        cem_iters=cem_iters,
        cem_seed=cem_seed,
        pred_hidden=pred_hidden,
        prop_hidden=prop_hidden,
        channels=channels,
    )
