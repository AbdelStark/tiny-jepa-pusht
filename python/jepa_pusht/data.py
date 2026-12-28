from __future__ import annotations

from pathlib import Path

import numpy as np

from jepa_pusht.spec import ACTION_BLOCK, IMG_SIZE, TEACHER_IMAGE


def resize_hwc_u8(image: np.ndarray, size: int) -> np.ndarray:
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        if arr.max() <= 1.5:
            arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
    src_h, src_w = arr.shape[0], arr.shape[1]
    ys = np.linspace(0, src_h - 1, size).astype(np.int32)
    xs = np.linspace(0, src_w - 1, size).astype(np.int32)
    return arr[ys][:, xs]


def student_image_tensor(image: np.ndarray):
    import torch

    resized = resize_hwc_u8(image, IMG_SIZE)
    chw = np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1))
    return torch.from_numpy(chw)


def load_hdf5_windows(
    path: str | Path,
    history_skip: int = ACTION_BLOCK,
    max_windows: int | None = None,
) -> dict[str, np.ndarray]:
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError("h5py is required to read Push-T expert trajectories") from exc

    with h5py.File(path, "r") as handle:
        pixels = _first_key(handle, ("pixels", "observation", "obs", "rgb"))
        actions = _first_key(handle, ("action", "actions"))
        episode = None
        for key in ("episode_idx", "ep_idx", "episode"):
            if key in handle:
                episode = np.asarray(handle[key])
                break
        pixels = np.asarray(pixels)
        actions = np.asarray(actions)

    if pixels.ndim == 4 and pixels.shape[-1] != 3 and pixels.shape[1] == 3:
        pixels = np.transpose(pixels, (0, 2, 3, 1))

    if episode is None:
        episode = np.zeros(len(pixels), dtype=np.int32)

    windows = []
    action_blocks = []
    next_pixels = []
    teacher_pixels = []
    count = 0
    for index in range(len(pixels) - history_skip):
        if episode[index] != episode[index + history_skip]:
            continue
        block = actions[index : index + history_skip]
        if block.shape[0] != history_skip:
            continue
        windows.append(resize_hwc_u8(pixels[index], IMG_SIZE))
        next_pixels.append(resize_hwc_u8(pixels[index + history_skip], IMG_SIZE))
        teacher_pixels.append(_ensure_hwc(pixels[index], TEACHER_IMAGE))
        action_blocks.append(block.reshape(-1).astype(np.float32))
        count += 1
        if max_windows is not None and count >= max_windows:
            break
    if not windows:
        raise RuntimeError(f"no training windows found in {path}")
    return {
        "obs": np.stack(windows),
        "next_obs": np.stack(next_pixels),
        "teacher_obs": np.stack(teacher_pixels),
        "action_block": np.stack(action_blocks),
    }


def _first_key(handle, keys: tuple[str, ...]):
    for key in keys:
        if key in handle:
            return handle[key]
    raise KeyError(f"none of {keys} found in dataset")


def _ensure_hwc(image: np.ndarray, size: int) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[0] == 3:
        arr = np.transpose(arr, (1, 2, 0))
    return resize_hwc_u8(arr, size)


def synthetic_windows(n: int = 32, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    obs = rng.integers(0, 256, size=(n, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    delta = rng.integers(-8, 9, size=obs.shape, dtype=np.int16)
    nxt = np.clip(obs.astype(np.int16) + delta, 0, 255).astype(np.uint8)
    actions = rng.uniform(-1.0, 1.0, size=(n, ACTION_BLOCK * 2)).astype(np.float32)
    teacher = np.stack([resize_hwc_u8(frame, TEACHER_IMAGE) for frame in obs])
    return {
        "obs": obs,
        "next_obs": nxt,
        "teacher_obs": teacher,
        "action_block": actions,
    }
