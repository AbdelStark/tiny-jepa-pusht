from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from jepa_pusht.data import student_image_tensor
from jepa_pusht.student import StudentConfig, StudentWorldModel


def _batch_images(frames: np.ndarray) -> torch.Tensor:
    tensors = [student_image_tensor(frame) for frame in frames]
    return torch.stack(tensors, dim=0)


def distill_student(
    student: StudentWorldModel,
    windows: dict[str, np.ndarray],
    teacher_latents: np.ndarray | None,
    *,
    epochs: int = 5,
    batch_size: int = 32,
    lr: float = 3e-4,
    device: str = "cpu",
    lambda_pred: float = 1.0,
    lambda_teacher: float = 1.0,
) -> list[dict[str, float]]:
    student.to(device)
    student.train()
    obs = _batch_images(windows["obs"])
    nxt = _batch_images(windows["next_obs"])
    actions = torch.from_numpy(windows["action_block"].astype(np.float32))
    if teacher_latents is None:
        teacher = torch.zeros(obs.shape[0], student.to_teacher.out_features)
        use_teacher = False
    else:
        teacher = torch.from_numpy(teacher_latents.astype(np.float32))
        use_teacher = True
    loader = DataLoader(
        TensorDataset(obs, nxt, actions, teacher),
        batch_size=batch_size,
        shuffle=True,
    )
    optim = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4)
    history: list[dict[str, float]] = []
    for epoch in range(epochs):
        total = 0.0
        pred_total = 0.0
        teacher_total = 0.0
        steps = 0
        for batch_obs, batch_next, batch_act, batch_teacher in loader:
            batch_obs = batch_obs.to(device)
            batch_next = batch_next.to(device)
            batch_act = batch_act.to(device)
            batch_teacher = batch_teacher.to(device)
            out = student(batch_obs, batch_act, batch_next)
            pred_loss = torch.mean((out["pred"] - out["z_next"].detach()) ** 2)
            if use_teacher:
                teacher_loss = torch.mean((out["teacher_hat"] - batch_teacher) ** 2)
            else:
                teacher_loss = torch.zeros((), device=device)
            loss = lambda_pred * pred_loss + lambda_teacher * teacher_loss
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            total += float(loss.detach())
            pred_total += float(pred_loss.detach())
            teacher_total += float(teacher_loss.detach())
            steps += 1
        history.append(
            {
                "epoch": float(epoch),
                "loss": total / max(steps, 1),
                "pred_loss": pred_total / max(steps, 1),
                "teacher_loss": teacher_total / max(steps, 1),
            }
        )
    student.eval()
    return history


def save_student(student: StudentWorldModel, path: str | Path) -> None:
    payload = {
        "config": student.config.__dict__,
        "state_dict": student.state_dict(),
    }
    torch.save(payload, path)


def load_student(path: str | Path, device: str = "cpu") -> StudentWorldModel:
    payload = torch.load(path, map_location=device, weights_only=False)
    config = StudentConfig(**payload["config"])
    student = StudentWorldModel(config)
    student.load_state_dict(payload["state_dict"])
    student.to(device)
    student.eval()
    return student
