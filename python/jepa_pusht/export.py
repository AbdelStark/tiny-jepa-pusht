from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from jepa_pusht.format import TensorRecord, save_jepa
from jepa_pusht.quant import activation_scale, flags_for, layer_records, make_header
from jepa_pusht.spec import (
    EVAL_ELITES,
    EVAL_ITERS,
    EVAL_SAMPLES,
    EVAL_SEED,
)
from jepa_pusht.student import StudentWorldModel


def _numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy().astype(np.float64)


def calibrate_scales(
    student: StudentWorldModel,
    images: np.ndarray,
    device: str = "cpu",
) -> dict[str, float]:
    from jepa_pusht.data import student_image_tensor

    student.eval()
    student.to(device)
    maxima = {
        "input": 1.0,
        "enc.conv0": 1e-6,
        "enc.conv1": 1e-6,
        "enc.conv2": 1e-6,
        "enc.conv3": 1e-6,
        "enc.fc": 1e-6,
        "pred.fc0": 1e-6,
        "pred.fc1": 1e-6,
        "pred.fc2": 1e-6,
        "prop.fc0": 1e-6,
        "prop.fc1": 1e-6,
    }
    with torch.no_grad():
        for image in images:
            tensor = student_image_tensor(image).unsqueeze(0).to(device)
            feat = tensor
            maxima["input"] = max(maxima["input"], float(tensor.abs().max()))
            conv_index = 0
            for module in student.encoder.conv:
                feat = module(feat)
                if isinstance(module, nn.Conv2d):
                    maxima[f"enc.conv{conv_index}"] = max(
                        maxima[f"enc.conv{conv_index}"],
                        float(feat.abs().max()),
                    )
                    conv_index += 1
            pooled = feat.mean(dim=(2, 3))
            latent = student.encoder.fc(pooled)
            maxima["enc.fc"] = max(maxima["enc.fc"], float(latent.abs().max()))
            action = torch.zeros(1, student.config.action_span, device=device)
            hidden = torch.cat([latent, action], dim=-1)
            for index, module in enumerate(student.predictor.net):
                hidden = module(hidden)
                if isinstance(module, nn.Linear):
                    key = f"pred.fc{index // 2}"
                    maxima[key] = max(maxima[key], float(hidden.abs().max()))
            if student.proposal is not None:
                prop = torch.cat([latent, latent], dim=-1)
                for index, module in enumerate(student.proposal.net):
                    prop = module(prop)
                    if isinstance(module, nn.Linear):
                        key = f"prop.fc{index // 2}"
                        maxima[key] = max(maxima[key], float(prop.abs().max()))
    return {name: activation_scale(value) for name, value in maxima.items()}


def export_student(
    student: StudentWorldModel,
    path: str | Path,
    *,
    bits: int = 8,
    images: np.ndarray | None = None,
    smoke: bool = False,
    cem_samples: int = EVAL_SAMPLES,
    cem_elites: int = EVAL_ELITES,
    cem_iters: int = EVAL_ITERS,
    cem_seed: int = EVAL_SEED,
) -> bytes:
    if images is None:
        rng = np.random.default_rng(0)
        images = rng.integers(0, 256, size=(8, student.config.img_size, student.config.img_size, 3), dtype=np.uint8)
    scales = calibrate_scales(student, images)
    records: list[TensorRecord] = []
    convs = [module for module in student.encoder.conv if isinstance(module, nn.Conv2d)]
    in_scale = 1.0 / 256.0
    for index, conv in enumerate(convs):
        layer, in_scale = layer_records(
            f"enc.conv{index}",
            _numpy(conv.weight),
            _numpy(conv.bias),
            in_scale,
            scales[f"enc.conv{index}"],
            bits,
        )
        records.extend(layer)
    layer, latent_scale = layer_records(
        "enc.fc",
        _numpy(student.encoder.fc.weight),
        _numpy(student.encoder.fc.bias),
        in_scale,
        scales["enc.fc"],
        bits,
    )
    records.extend(layer)

    pred_linears = [module for module in student.predictor.net if isinstance(module, nn.Linear)]
    pred_in_scale = latent_scale
    for index, linear in enumerate(pred_linears):
        layer, pred_in_scale = layer_records(
            f"pred.fc{index}",
            _numpy(linear.weight),
            _numpy(linear.bias),
            pred_in_scale,
            scales[f"pred.fc{index}"],
            bits,
        )
        records.extend(layer)

    has_proposal = student.proposal is not None
    if has_proposal:
        prop_linears = [module for module in student.proposal.net if isinstance(module, nn.Linear)]
        prop_in_scale = latent_scale
        for index, linear in enumerate(prop_linears):
            layer, prop_in_scale = layer_records(
                f"prop.fc{index}",
                _numpy(linear.weight),
                _numpy(linear.bias),
                prop_in_scale,
                scales[f"prop.fc{index}"],
                bits,
            )
            records.extend(layer)

    header = make_header(
        flags=flags_for(bits, has_proposal, smoke=smoke),
        img_size=student.config.img_size,
        latent_dim=student.config.latent_dim,
        action_dim=student.config.action_dim,
        action_block=student.config.action_block,
        horizon=student.config.horizon,
        cem_samples=cem_samples,
        cem_elites=cem_elites,
        cem_iters=cem_iters,
        cem_seed=cem_seed,
        pred_hidden=student.config.pred_hidden,
        prop_hidden=student.config.prop_hidden,
        channels=student.config.channels,
    )
    return save_jepa(str(path), header, records)
