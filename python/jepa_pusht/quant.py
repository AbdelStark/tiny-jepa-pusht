"""Symmetric per-output-channel weight quantization, shared by QAT and export."""

from __future__ import annotations

import math

import numpy as np
import torch

from jepa_pusht.errors import fail
from jepa_pusht.spec import MAX_SHIFT, MULT_BITS

QMAX = {8: 127, 4: 7}
# Clip candidates as fractions of the channel's max |w|. At 8 bits clipping never helps.
CLIP_GRID = {8: (1.0,), 4: tuple(np.linspace(0.4, 1.0, 13))}


@torch.no_grad()
def weight_scale(weight: torch.Tensor, bits: int) -> torch.Tensor:
    """Per-output-channel step size minimizing squared quantization error over CLIP_GRID."""
    if type(bits) is not int or bits not in QMAX:
        fail("E_CONFIG", "bits")
    if (
        weight.dtype != torch.float32
        or weight.device.type != "cpu"
        or weight.ndim < 2
        or not weight.numel()
    ):
        fail("E_INPUT", "weight")
    if not torch.isfinite(weight).all():
        fail("E_NUMERIC", "weight")
    flat = weight.flatten(1)
    peak = flat.abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
    qmax = QMAX[bits]
    best, best_error = peak / qmax, None
    if len(CLIP_GRID[bits]) > 1:
        for clip in CLIP_GRID[bits]:
            scale = peak * clip / qmax
            error = ((flat / scale).round().clamp(-qmax, qmax) * scale - flat).square()
            error = error.sum(dim=1, keepdim=True)
            if best_error is None:
                best, best_error = scale, error
            else:
                better = error < best_error
                best = torch.where(better, scale, best)
                best_error = torch.where(better, error, best_error)
    return best.view(-1, *[1] * (weight.dim() - 1))


def fake_quant(weight: torch.Tensor, bits: int) -> torch.Tensor:
    """Quantize-dequantize with a straight-through gradient. ``bits == 0`` is a no-op."""
    if type(bits) is int and bits == 0:
        return weight
    scale = weight_scale(weight, bits)
    quantized = (weight / scale).round().clamp(-QMAX[bits], QMAX[bits]) * scale
    return weight + (quantized - weight).detach()


@torch.no_grad()
def quantize_weight(weight: torch.Tensor, bits: int) -> tuple[np.ndarray, np.ndarray]:
    """Integer weights and the per-channel step size (float64)."""
    scale = weight_scale(weight, bits)
    q = (weight / scale).round().clamp(-QMAX[bits], QMAX[bits])
    return q.numpy().astype(np.int8), scale.flatten().numpy().astype(np.float64)


def fixed_multipliers(real: np.ndarray) -> tuple[np.ndarray, int]:
    """Approximate each ``real[i]`` by ``mult[i] / 2**shift`` with mult < 2**MULT_BITS."""
    if (
        not isinstance(real, np.ndarray)
        or real.dtype != np.float64
        or real.ndim != 1
        or real.size == 0
    ):
        fail("E_INPUT", "ratio")
    if not np.all(np.isfinite(real)) or np.any(real <= 0) or real.max() >= 1 << MULT_BITS:
        fail("E_NUMERIC", "ratio")
    shift = MULT_BITS - 1 - math.floor(math.log2(real.max()))
    shift = min(max(shift, 0), MAX_SHIFT)
    mult = np.rint(real * 2.0**shift)
    if mult.max() == 1 << MULT_BITS:
        shift -= 1
        mult = np.rint(real * 2.0**shift)
    if (
        shift < 0
        or np.any(mult < 1)
        or mult.max() >= 1 << MULT_BITS
        or np.any(np.abs(mult / 2.0**shift - real) > 2.0 ** (-shift - 1) + np.spacing(real))
    ):
        fail("E_NUMERIC", "multiplier")
    return mult.astype(np.int32), shift
