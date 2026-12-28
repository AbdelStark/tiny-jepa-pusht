from __future__ import annotations

import numpy as np

from jepa_pusht.format import TensorRecord, save_jepa
from jepa_pusht.quant import flags_for, layer_records, make_header
from jepa_pusht.spec import (
    ACTION_BLOCK,
    ACTION_DIM,
    DEFAULT_CHANNELS,
    DEFAULT_PRED_HIDDEN,
    DEFAULT_PROP_HIDDEN,
    HORIZON,
    IMG_SIZE,
    SMOKE_ELITES,
    SMOKE_ITERS,
    SMOKE_LATENT,
    SMOKE_SAMPLES,
    SMOKE_SEED,
)


def _rng_weights(rng: np.random.Generator, shape: tuple[int, ...], scale: float) -> np.ndarray:
    fan_in = int(np.prod(shape[1:])) if len(shape) > 1 else shape[0]
    std = scale / max(fan_in, 1) ** 0.5
    return rng.normal(0.0, std, size=shape).astype(np.float64)


def build_smoke_tensors(
    *,
    latent_dim: int = SMOKE_LATENT,
    bits: int = 8,
    with_proposal: bool = True,
    seed: int = 7,
) -> list[TensorRecord]:
    rng = np.random.default_rng(seed)
    channels = DEFAULT_CHANNELS
    records: list[TensorRecord] = []
    in_scale = 1.0 / 256.0
    hidden_scale = 1.0 / 128.0
    in_c = 3
    for index, out_c in enumerate(channels):
        weight = _rng_weights(rng, (out_c, in_c, 3, 3), 1.0)
        bias = rng.normal(0.0, 0.05, size=(out_c,))
        layer, _ = layer_records(
            f"enc.conv{index}",
            weight,
            bias,
            in_scale,
            hidden_scale,
            bits,
        )
        records.extend(layer)
        in_c = out_c
        in_scale = hidden_scale
    fc_w = _rng_weights(rng, (latent_dim, channels[-1]), 1.0)
    fc_b = rng.normal(0.0, 0.05, size=(latent_dim,))
    layer, _ = layer_records("enc.fc", fc_w, fc_b, hidden_scale, hidden_scale, bits)
    records.extend(layer)

    action_span = ACTION_DIM * ACTION_BLOCK
    pred_in = latent_dim + action_span
    pred_h = DEFAULT_PRED_HIDDEN
    pred_shapes = [
        ("pred.fc0", (pred_h, pred_in)),
        ("pred.fc1", (pred_h, pred_h)),
        ("pred.fc2", (latent_dim, pred_h)),
    ]
    pred_in_scale = hidden_scale
    for name, shape in pred_shapes:
        weight = _rng_weights(rng, shape, 0.6)
        bias = rng.normal(0.0, 0.02, size=(shape[0],))
        out_scale = hidden_scale
        layer, _ = layer_records(name, weight, bias, pred_in_scale, out_scale, bits)
        records.extend(layer)
        pred_in_scale = out_scale

    if with_proposal:
        prop_h = DEFAULT_PROP_HIDDEN
        prop_out = HORIZON * action_span
        shapes = [
            ("prop.fc0", (prop_h, latent_dim * 2)),
            ("prop.fc1", (prop_out, prop_h)),
        ]
        prop_scale = hidden_scale
        for name, shape in shapes:
            weight = _rng_weights(rng, shape, 0.4)
            bias = np.zeros(shape[0], dtype=np.float64)
            layer, _ = layer_records(name, weight, bias, prop_scale, hidden_scale, bits)
            records.extend(layer)
            prop_scale = hidden_scale
    return records


def export_smoke(path: str, bits: int = 8, with_proposal: bool = True) -> bytes:
    header = make_header(
        flags=flags_for(bits, with_proposal, smoke=True),
        img_size=IMG_SIZE,
        latent_dim=SMOKE_LATENT,
        action_dim=ACTION_DIM,
        action_block=ACTION_BLOCK,
        horizon=HORIZON,
        cem_samples=SMOKE_SAMPLES,
        cem_elites=SMOKE_ELITES,
        cem_iters=SMOKE_ITERS,
        cem_seed=SMOKE_SEED,
        pred_hidden=DEFAULT_PRED_HIDDEN,
        prop_hidden=DEFAULT_PROP_HIDDEN,
        channels=DEFAULT_CHANNELS,
    )
    tensors = build_smoke_tensors(bits=bits, with_proposal=with_proposal)
    return save_jepa(path, header, tensors)
