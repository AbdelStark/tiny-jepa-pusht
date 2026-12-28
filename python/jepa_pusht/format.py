"""`.jepa` v2 container: 128-byte header, 64-byte directory entries, payload.

Layout is documented in docs/FORMAT.md. The SHA-256 covers the whole file except itself.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass, field, replace

import numpy as np

MAGIC = b"JEPA"
VERSION = 2
HEADER_BYTES = 128
ENTRY_BYTES = 64
NAME_BYTES = 24

FLAG_INT4 = 1
FLAG_PROPOSAL = 2
FLAG_SMOKE = 4

I8, I4, I32 = 0, 1, 2


@dataclass(frozen=True)
class CemConfig:
    samples: int
    elites: int
    iters: int
    init_std: int = 8192
    min_std: int = 1

    def __post_init__(self) -> None:
        if not 2 <= self.elites <= self.samples:
            raise ValueError("CEM needs 2 <= elites <= samples")


@dataclass(frozen=True)
class Header:
    flags: int
    img_size: int
    latent_dim: int
    action_dim: int
    action_block: int
    horizon: int
    cem: CemConfig
    cem_seed: int
    action_mean_q16: tuple[int, int]
    action_std_q16: tuple[int, int]

    @property
    def has_proposal(self) -> bool:
        return bool(self.flags & FLAG_PROPOSAL)

    @property
    def is_smoke(self) -> bool:
        return bool(self.flags & FLAG_SMOKE)

    @property
    def action_span(self) -> int:
        return self.action_dim * self.action_block

    @property
    def plan_len(self) -> int:
        return self.horizon * self.action_span


@dataclass(frozen=True)
class Tensor:
    dtype: int
    data: np.ndarray


@dataclass(frozen=True)
class JepaFile:
    header: Header
    tensors: dict[str, Tensor] = field(default_factory=dict)
    raw: bytes = b""

    def __getitem__(self, name: str) -> np.ndarray:
        return self.tensors[name].data

    def with_cem(self, cem: CemConfig) -> JepaFile:
        """The same model with a different default planning budget."""
        header = replace(self.header, cem=cem)
        return parse(serialize(header, self.tensors))

    def without_proposal(self) -> JepaFile:
        """The same model with CEM started from a zero mean."""
        header = replace(self.header, flags=self.header.flags & ~FLAG_PROPOSAL)
        kept = {k: v for k, v in self.tensors.items() if not k.startswith("prop.")}
        return parse(serialize(header, kept))

    def byte_accounting(self) -> dict[str, int]:
        groups = {"weights": 0, "biases": 0, "requantization": 0}
        for name, t in self.tensors.items():
            suffix = name.rsplit(".", 1)[1]
            key = {"w": "weights", "b": "biases"}.get(suffix, "requantization")
            groups[key] += len(_pack(t))
        directory = ENTRY_BYTES * len(self.tensors)
        return {"total": len(self.raw), "header": HEADER_BYTES, "directory": directory, **groups}


def _pack(tensor: Tensor) -> bytes:
    flat = np.asarray(tensor.data).reshape(-1)
    if tensor.dtype == I8:
        return flat.astype(np.int8).tobytes()
    if tensor.dtype == I32:
        return flat.astype("<i4").tobytes()
    if tensor.dtype == I4:
        if flat.size and np.abs(flat).max() > 7:
            raise ValueError("int4 weights must lie in [-7, 7]")
        nibbles = np.append(flat, 0) if flat.size % 2 else flat
        nibbles = nibbles.astype(np.int8).view(np.uint8) & 0xF
        return (nibbles[0::2] | (nibbles[1::2] << 4)).tobytes()
    raise ValueError(f"unsupported dtype {tensor.dtype}")


def _unpack(dtype: int, shape: tuple[int, ...], blob: bytes) -> np.ndarray:
    count = int(np.prod(shape))
    expected = {I8: count, I4: (count + 1) // 2, I32: 4 * count}.get(dtype)
    if expected is None:
        raise ValueError(f"unsupported dtype {dtype}")
    if expected != len(blob):
        raise ValueError("tensor byte count does not match its shape")
    if dtype == I8:
        flat = np.frombuffer(blob, np.int8)
    elif dtype == I32:
        flat = np.frombuffer(blob, "<i4")
    else:
        raw = np.frombuffer(blob, np.uint8)
        nibbles = np.stack([raw & 0xF, raw >> 4], axis=1).reshape(-1)[:count]
        flat = ((nibbles.astype(np.int16) ^ 8) - 8).astype(np.int8)
    return flat.reshape(shape).copy()


def serialize(header: Header, tensors: dict[str, Tensor]) -> bytes:
    directory, payload = bytearray(), bytearray()
    for name, tensor in tensors.items():
        blob = _pack(tensor)
        encoded = name.encode()
        if len(encoded) >= NAME_BYTES:
            raise ValueError(f"tensor name too long: {name}")
        shape = tensor.data.shape
        entry = bytearray(ENTRY_BYTES)
        entry[: len(encoded)] = encoded
        entry[24], entry[25] = len(shape), tensor.dtype
        struct.pack_into("<4H", entry, 26, *shape, *([1] * (4 - len(shape))))
        struct.pack_into("<2I", entry, 34, len(payload), len(blob))
        directory += entry
        payload += blob
    h, out = header, bytearray(HEADER_BYTES)
    out[:4] = MAGIC
    struct.pack_into("<2H2I", out, 4, VERSION, h.flags, HEADER_BYTES, len(payload))
    struct.pack_into(
        "<8H", out, 48, h.img_size, h.latent_dim, h.action_dim, h.action_block, h.horizon,
        h.cem.samples, h.cem.elites, h.cem.iters,
    )  # fmt: skip
    struct.pack_into("<Q3H", out, 64, h.cem_seed, len(tensors), h.cem.init_std, h.cem.min_std)
    struct.pack_into("<4i", out, 80, *h.action_mean_q16, *h.action_std_q16)
    raw = out + directory + payload
    raw[16:48] = _digest(raw)
    return bytes(raw)


def _digest(raw: bytes) -> bytes:
    return hashlib.sha256(bytes(raw[:16]) + bytes(raw[48:])).digest()


def parse(raw: bytes) -> JepaFile:
    if len(raw) < HEADER_BYTES or raw[:4] != MAGIC:
        raise ValueError("not a .jepa file")
    version, flags, header_bytes, payload_bytes = struct.unpack_from("<2H2I", raw, 4)
    if version != VERSION:
        raise ValueError(f"unsupported .jepa version {version}")
    seed, count, init_std, min_std = struct.unpack_from("<Q3H", raw, 64)
    payload_at = HEADER_BYTES + count * ENTRY_BYTES
    if header_bytes != HEADER_BYTES or len(raw) != payload_at + payload_bytes:
        raise ValueError("declared size does not match file length")
    if _digest(raw) != raw[16:48]:
        raise ValueError("SHA-256 mismatch")
    img, latent, adim, ablock, horizon, samples, elites, iters = struct.unpack_from("<8H", raw, 48)
    scale = struct.unpack_from("<4i", raw, 80)
    header = Header(
        flags, img, latent, adim, ablock, horizon,
        CemConfig(samples, elites, iters, init_std, min_std), seed, scale[:2], scale[2:],
    )  # fmt: skip
    tensors = {}
    for at in range(HEADER_BYTES, payload_at, ENTRY_BYTES):
        entry = raw[at : at + ENTRY_BYTES]
        name = entry[:NAME_BYTES].split(b"\0", 1)[0].decode()
        shape = struct.unpack_from("<4H", entry, 26)[: entry[24]]
        start, size = struct.unpack_from("<2I", entry, 34)
        blob = raw[payload_at + start : payload_at + start + size]
        tensors[name] = Tensor(entry[25], _unpack(entry[25], shape, blob))
    return JepaFile(header, tensors, raw)


def load(path) -> JepaFile:
    with open(path, "rb") as handle:
        return parse(handle.read())
