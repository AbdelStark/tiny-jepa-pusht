"""Convert a trained student into an integer `.jepa` file.

Scales. An integer tensor ``q`` represents ``q * scale``:

    pixels    (2p - 255) / 255            scale 1/255, exact
    actions   q / 8192                    in dataset standard deviations
    latents   one shared scale, so z, the predictor residual and the goal are comparable
    others    calibrated max |activation| * HEADROOM mapped to 32767

Actions are requantized to the latent scale before they are concatenated with z.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as F

from jepa_pusht.errors import ExecutionError, StageError, fail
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
from jepa_pusht.integer import IntegerModel
from jepa_pusht.provenance import digest
from jepa_pusht.quant import fixed_multipliers, quantize_weight
from jepa_pusht.records import HEADROOM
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

if TYPE_CHECKING:
    from jepa_pusht.train import LabelSet

DEFAULT_CEM = CemConfig(CEM_SAMPLES, CEM_ELITES, CEM_ITERS)


def _validate(images: np.ndarray, blocks: np.ndarray) -> None:
    if (
        not isinstance(images, np.ndarray)
        or images.dtype != np.uint8
        or images.ndim != 4
        or images.shape[1:] != (64, 64, 3)
        or not len(images)
        or not isinstance(blocks, np.ndarray)
        or blocks.shape != (len(images), 5, 10)
        or blocks.dtype != np.float32
        or not np.isfinite(blocks).all()
    ):
        fail("E_INPUT", "calibration")


def _actions(blocks: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    expert = torch.from_numpy(np.ascontiguousarray(blocks))
    noise = torch.randn(
        expert.shape, generator=torch.Generator(device="cpu").manual_seed(0), dtype=torch.float32
    )
    return expert, noise, 2.0 * noise


@torch.inference_mode()
def calibrate(
    student: Student, images: np.ndarray, blocks: np.ndarray, *, batch: int = 64
) -> dict[str, float]:
    """Collect global extrema. A proposal at a batch edge sees the preceding global row."""
    _validate(images, blocks)
    if (
        type(batch) is not int
        or not 1 <= batch <= 64
        or student.training
        or not all(isinstance(n, torch.nn.Identity) for n in student.norms)
    ):
        fail("E_CONFIG", "calibration")
    peak: dict[str, float] = {}

    def record(name: str, value: torch.Tensor) -> torch.Tensor:
        maximum = float(value.abs().amax())
        if not np.isfinite(maximum):
            fail("E_NUMERIC", name)
        peak[name] = max(peak.get(name, 1e-6), maximum)
        return value

    latents = []
    for at in range(0, len(images), batch):
        rgb = torch.from_numpy(np.ascontiguousarray(images[at : at + batch]))
        x = (2.0 * rgb.permute(0, 3, 1, 2).float() - 255.0) / 255.0
        for i, conv in enumerate(student.convs):
            x = F.relu(record(f"enc.conv{i}", conv(x)))
        latents.append(record("enc.fc", student.fc(x.flatten(1))))
    z0 = torch.cat(latents)
    for actions in _actions(blocks):
        record("pred.act", actions)
        z = z0
        for t in range(HORIZON):
            h = F.relu(record("pred.fc0", student.pred[0](torch.cat([z, actions[:, t]], -1))))
            h = F.relu(record("pred.fc1", student.pred[1](h)))
            delta = record("pred.fc2", student.pred[2](h))
            z = record("pred.add", z + delta)
    if student.prop is not None:
        h = F.relu(record("prop.fc0", student.prop[0](torch.cat([z0, z0.roll(1, 0)], -1))))
        record("prop.fc1", student.prop[1](h))
    peak["latent"] = max(
        peak["enc.fc"], peak["pred.fc2"], peak["pred.add"], ACTION_LIMIT / ACTION_ONE / HEADROOM
    )
    return peak


def _i32(values: np.ndarray, field: str) -> np.ndarray:
    rounded = np.rint(values)
    if not np.isfinite(rounded).all() or np.any(rounded < -(2**31)) or np.any(rounded >= 2**31):
        fail("E_NUMERIC", field)
    return rounded.astype(np.int32)


def q16(values: np.ndarray) -> tuple[int, int]:
    if not isinstance(values, np.ndarray) or values.dtype != np.float64 or values.shape != (2,):
        fail("E_INPUT", "scaler")
    with np.errstate(over="ignore"):
        x, y = _i32(values * 65536, "scaler")
    return int(x), int(y)


def _convert(
    student: Student,
    bits: int,
    images: np.ndarray,
    blocks: np.ndarray,
    action_mean: np.ndarray,
    action_std: np.ndarray,
    cem: CemConfig,
    smoke: bool,
) -> tuple[JepaFile, dict[str, Any]]:
    _validate(images, blocks)
    if (
        type(smoke) is not bool
        or not isinstance(cem, CemConfig)
        or type(bits) is not int
        or bits not in (4, 8)
    ):
        fail("E_CONFIG", "export")
    means, stds = q16(action_mean), q16(action_std)
    for mean, std in zip(means, stds, strict=True):
        bound = (32767 * std + 4096) // 8192
        if std <= 0 or mean - bound < -(2**31) or mean + bound >= 2**31:
            fail("E_NUMERIC", "scaler")
    student = copy.deepcopy(student).eval()
    student.fuse_batchnorm()
    student.set_bits(bits)
    peak = calibrate(student, images, blocks)
    latent = peak["latent"] * HEADROOM / ACT_MAX
    action = 1.0 / ACTION_ONE
    out_scale = {"enc.fc": latent, "pred.fc2": latent, "prop.fc1": action}
    in_scale = {"enc.conv0": PIXEL_SCALE, "pred.fc0": latent, "prop.fc0": latent}
    layers: dict[str, Any] = {}
    tensors: dict[str, Tensor] = {}
    previous = PIXEL_SCALE
    for name, module in student.quant_layers().items():
        s_in = in_scale.get(name, previous)
        s_out = out_scale.get(name, peak[name] * HEADROOM / ACT_MAX)
        weight, s_w = quantize_weight(module.weight.detach(), bits)
        bias = _i32(module.bias.detach().numpy().astype(np.float64) / (s_w * s_in), name)
        try:
            mult, shift = fixed_multipliers(s_w * s_in / s_out)
        except StageError as error:
            raise ExecutionError("E_NUMERIC", name) from error
        tensors[f"{name}.w"] = Tensor(I4 if bits == 4 else I8, weight)
        tensors[f"{name}.b"] = Tensor(I32, bias)
        tensors[f"{name}.mult"] = Tensor(I32, mult)
        tensors[f"{name}.shift"] = Tensor(I32, np.array([shift], np.int32))
        layers[name] = {"peak": peak[name], "input": s_in, "output": s_out, "weight": s_w.tolist()}
        previous = s_out
    for name, s_in in (("pred.act", action), ("pred.add", latent)):
        layers[name] = {"peak": peak[name], "input": s_in, "output": latent, "weight": []}
    mult, shift = fixed_multipliers(np.array([action / latent]))
    tensors["pred.act.mult"] = Tensor(I32, mult)
    tensors["pred.act.shift"] = Tensor(I32, np.array([shift], np.int32))
    flags = (FLAG_INT4 if bits == 4 else 0) | (FLAG_SMOKE if smoke else 0)
    flags |= FLAG_PROPOSAL if student.prop is not None else 0
    header = Header(
        flags,
        IMG_SIZE,
        student.config.latent_dim,
        ACTION_DIM,
        ACTION_BLOCK,
        HORIZON,
        cem,
        CEM_SEED,
        means,
        stds,
    )
    file = parse(serialize(header, tensors))
    if file.header != header or any(
        not np.array_equal(file[k], v.data) for k, v in tensors.items()
    ):
        fail("E_PARITY", "serialization")
    return file, layers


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
    return _convert(student, bits, images, blocks, action_mean, action_std, cem, smoke)[0]


class _Observed(IntegerModel):
    """Count widened values before saturation in the independent integer implementation."""

    def __init__(self, file: JepaFile, layers: dict[str, Any]) -> None:
        super().__init__(file)
        self.layers = layers
        for layer in layers.values():
            layer.update(clipped=0, values=0)

    def _saturate(self, name: str, value: np.ndarray) -> np.ndarray:
        out = super()._saturate(name, value)
        self.layers[name]["clipped"] += int(np.count_nonzero(out != value))
        self.layers[name]["values"] += value.size
        return out

    def measure(self, images: np.ndarray, blocks: np.ndarray) -> None:
        z = np.stack([self.encode(img) for img in images]).astype(np.int64)
        for actions in _actions(blocks):
            plans = (
                np.rint(actions.numpy().astype(np.float64) * ACTION_ONE)
                .clip(-ACTION_LIMIT, ACTION_LIMIT)
                .astype(np.int64)
            )
            current = z
            for t in range(HORIZON):
                current = self._predict(current, plans[:, t])
        if self.header.has_proposal:
            h = self._affine(
                "prop.fc0", np.concatenate([z, np.roll(z, 1, axis=0)], axis=1), relu=True
            )
            self._affine("prop.fc1", h)
        if any(layer["values"] <= 0 for layer in self.layers.values()):
            fail("E_NUMERIC", "sample_count")


def export_measured(
    student: Student, labels: LabelSet, bits: int, cem: CemConfig, *, smoke: bool = False
) -> tuple[JepaFile, dict[str, Any]]:
    starts = labels.train_starts
    selected = starts[:: max(1, len(starts) // 2048)][:2048]
    images, blocks = labels.image[selected], labels.blocks_for(selected)
    file, layers = _convert(
        student, bits, images, blocks, labels.action_mean, labels.action_std, cem, smoke
    )
    _Observed(file, layers).measure(images, blocks)
    pairs = np.column_stack((labels.episode[selected], labels.step[selected]))
    scales = {
        "schema": 1,
        "kind": "scales",
        "windows": len(selected),
        "pairs_sha256": digest(pairs.tolist()),
        "shards": labels.archives,
        "noise_seed": 0,
        "headroom": HEADROOM,
        "latent_scale": layers["enc.fc"]["output"],
        "mean": labels.action_mean.tolist(),
        "std": labels.action_std.tolist(),
        "layers": layers,
    }
    return file, scales


def latent_scale(file: JepaFile) -> float:
    """Recover one latent LSB up to the rounding of the action requantizer."""
    ratio = float(file["pred.act.mult"][0]) / 2.0 ** int(file["pred.act.shift"][0])
    return 1.0 / (ACTION_ONE * ratio)
