from __future__ import annotations

import torch
from torch import nn

from jepa_pusht.quant import fake_quant_weight
from jepa_pusht.student import StudentWorldModel


def _qat_modules(student: StudentWorldModel) -> list[nn.Module]:
    modules: list[nn.Module] = []
    for module in student.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            modules.append(module)
    return modules


def qat_finetune(
    student: StudentWorldModel,
    windows: dict,
    *,
    bits: int = 8,
    epochs: int = 2,
    batch_size: int = 32,
    lr: float = 1e-4,
    device: str = "cpu",
) -> list[dict[str, float]]:
    from jepa_pusht.distill import _batch_images
    from torch.utils.data import DataLoader, TensorDataset
    import numpy as np

    student.to(device)
    student.train()
    obs = _batch_images(windows["obs"])
    nxt = _batch_images(windows["next_obs"])
    actions = torch.from_numpy(windows["action_block"].astype(np.float32))
    loader = DataLoader(TensorDataset(obs, nxt, actions), batch_size=batch_size, shuffle=True)
    optim = torch.optim.AdamW(student.parameters(), lr=lr)
    history: list[dict[str, float]] = []
    layers = _qat_modules(student)
    for epoch in range(epochs):
        total = 0.0
        steps = 0
        for batch_obs, batch_next, batch_act in loader:
            batch_obs = batch_obs.to(device)
            batch_next = batch_next.to(device)
            batch_act = batch_act.to(device)
            saved = []
            for layer in layers:
                saved.append(layer.weight.data.clone())
                layer.weight.data = fake_quant_weight(layer.weight.data, bits)
            z = student.encode(batch_obs)
            z_next = student.encode(batch_next)
            pred = student.predictor(z, batch_act)
            loss = torch.mean((pred - z_next.detach()) ** 2)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            for layer, weight in zip(layers, saved):
                layer.weight.data = weight
            optim.step()
            total += float(loss.detach())
            steps += 1
        history.append({"epoch": float(epoch), "loss": total / max(steps, 1), "bits": float(bits)})
    student.eval()
    return history
