"""Convert a trained student into an integer `.jepa` file.

Scales. An integer tensor ``q`` represents ``q * scale``:

    pixels    (2p - 255) / 255            scale 1/255, exact
    actions   q / 8192                    in dataset standard deviations
    latents   one shared scale, so z, the predictor residual and the goal are comparable
    others    calibrated max |activation| * HEADROOM mapped to 32767

Actions are requantized to the latent scale before they are concatenated with z.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from jepa_pusht.format import (
    FLAG_INT4,
    FLAG_PROPOSAL,
    FLAG_SMOKE,
    I4,
    I8,
    I32,
    CemConfig,
    Header,
    JepaFile,
    Tensor,
    parse,
    serialize,
)  # fmt: skip
from jepa_pusht.quant import fixed_multipliers, quantize_weight
from jepa_pusht.spec import (
    ACT_MAX,
    ACTION_BLOCK,
    ACTION_DIM,
    ACTION_LIMIT,
    ACTION_ONE,
    CEM_ELITES,
    CEM_ITERS,
    CEM_SAMPLES,
    CEM_SEED,
    HORIZON,
    IMG_SIZE,
    PIXEL_SCALE,
)  # fmt: skip
from jepa_pusht.student import Student

HEADROOM = 1.25
DEFAULT_CEM = CemConfig(CEM_SAMPLES, CEM_ELITES, CEM_ITERS)


@torch.no_grad()
def calibrate(student: Student, images: np.ndarray, blocks: np.ndarray) -> dict[str, float]:
    """Max |activation| per layer output on calibration images and action blocks (N, T, span).

    CEM explores wider actions than the expert, so predictor ranges are also measured on
    rollouts under unit-variance random actions.
    """
    peak: dict[str, float] = {}

    def record(name: str, value: torch.Tensor) -> torch.Tensor:
        peak[name] = max(peak.get(name, 1e-6), float(value.abs().max()))
        return value

    x = (2.0 * torch.from_numpy(images).permute(0, 3, 1, 2).float() - 255.0) / 255.0
    for i, conv in enumerate(student.convs):
        x = F.relu(record(f"enc.conv{i}", conv(x)))
    z0 = record("latent", student.fc(x.flatten(1)))
    expert = torch.from_numpy(blocks).float()
    noise = torch.randn(expert.shape, generator=torch.Generator().manual_seed(0))
    for actions in (expert, noise, 2.0 * noise):
        z = z0
        for t in range(actions.shape[1]):
            h = F.relu(record("pred.fc0", student.pred[0](torch.cat([z, actions[:, t]], -1))))
            h = F.relu(record("pred.fc1", student.pred[1](h)))
            z = record("latent", z + student.pred[2](h))
    if student.prop is not None:
        record("prop.fc0", student.prop[0](torch.cat([z0, z0.roll(1, 0)], -1)))
    return peak


def export_student(
    student: Student,
    *,
    bits: int,
    images: np.ndarray,
    blocks: np.ndarray,
    action_mean: np.ndarray,
    action_std: np.ndarray,
    cem: CemConfig = DEFAULT_CEM,
    smoke: bool = False,
) -> JepaFile:
    student.eval()
    student.fuse_batchnorm()
    student.set_bits(bits)
    peak = calibrate(student, images, blocks)
    # Actions share the latent scale at the predictor input, so it must span them too.
    peak["latent"] = max(peak["latent"], ACTION_LIMIT / ACTION_ONE / HEADROOM)

    def scale(name: str) -> float:
        return peak[name] * HEADROOM / ACT_MAX

    latent, action = scale("latent"), 1.0 / ACTION_ONE
    out_scale = {"enc.fc": latent, "pred.fc2": latent, "prop.fc1": action}
    in_scale = {"enc.conv0": PIXEL_SCALE, "pred.fc0": latent, "prop.fc0": latent}

    tensors: dict[str, Tensor] = {}
    previous = PIXEL_SCALE
    for name, module in student.quant_layers().items():
        s_in = in_scale.get(name, previous)
        s_out = out_scale[name] if name in out_scale else scale(name)
        weight, s_w = quantize_weight(module.weight.detach(), bits)
        bias = np.round(module.bias.detach().numpy().astype(np.float64) / (s_w * s_in))
        if np.abs(bias).max() > np.iinfo(np.int32).max:
            raise ValueError(f"{name}: bias does not fit in int32")
        mult, shift = fixed_multipliers(s_w * s_in / s_out)
        tensors[f"{name}.w"] = Tensor(I4 if bits == 4 else I8, weight)
        tensors[f"{name}.b"] = Tensor(I32, bias.astype(np.int32))
        tensors[f"{name}.mult"] = Tensor(I32, mult)
        tensors[f"{name}.shift"] = Tensor(I32, np.array([shift], np.int32))
        previous = s_out
    mult, shift = fixed_multipliers(np.array([action / latent]))
    tensors["pred.act.mult"] = Tensor(I32, mult)
    tensors["pred.act.shift"] = Tensor(I32, np.array([shift], np.int32))

    flags = (FLAG_INT4 if bits == 4 else 0) | (FLAG_SMOKE if smoke else 0)
    flags |= FLAG_PROPOSAL if student.prop is not None else 0

    def q16(values: np.ndarray) -> tuple[int, int]:
        x, y = np.round(np.asarray(values, np.float64) * 65536).astype(int).tolist()
        return x, y

    header = Header(
        flags, IMG_SIZE, student.config.latent_dim, ACTION_DIM, ACTION_BLOCK, HORIZON,
        cem, CEM_SEED, q16(action_mean), q16(action_std),
    )  # fmt: skip
    return parse(serialize(header, tensors))


def latent_scale(file: JepaFile) -> float:
    """Real value of one latent LSB, recovered from the stored action requantizer."""
    ratio = float(file["pred.act.mult"][0]) / 2.0 ** int(file["pred.act.shift"][0])
    return 1.0 / (ACTION_ONE * ratio)
