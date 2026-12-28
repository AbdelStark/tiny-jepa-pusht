"""`.jepa` v2 container: 128-byte header, 64-byte directory entries, payload.

Layout is documented in docs/FORMAT.md. The SHA-256 covers the whole file except itself.
"""

from __future__ import annotations

import hashlib
import math
import struct
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import NamedTuple, TypedDict

import numpy as np
from numpy.typing import NDArray

from jepa_pusht.errors import FileFailure, fail
from jepa_pusht.spec import MAX_SHIFT, MULT_BITS, valid_cem

MAX_FILE = 2 << 20
Values = NDArray[np.int8 | np.int32]


class ByteCounts(TypedDict):
    total: int
    header: int
    directory: int
    weights: int
    biases: int
    requantization: int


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
        if not valid_cem(self.samples, self.elites, self.iters, self.init_std, self.min_std):
            fail("E_INPUT", "cem")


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
    data: Values


@dataclass(frozen=True)
class JepaFile:
    header: Header
    tensors: Mapping[str, Tensor]
    raw: bytes

    def __getitem__(self, name: str) -> Values:
        return self.tensors[name].data

    def with_cem(self, cem: CemConfig) -> JepaFile:
        """The same model with a different default planning budget."""
        header = replace(self.header, cem=cem)
        return parse(serialize(header, self.tensors))

    def byte_accounting(self) -> ByteCounts:
        groups = {"weights": 0, "biases": 0, "requantization": 0}
        for name, t in self.tensors.items():
            suffix = name.rsplit(".", 1)[1]
            key = {"w": "weights", "b": "biases"}.get(suffix, "requantization")
            groups[key] += _size(t.dtype, t.data.shape)
        directory = ENTRY_BYTES * len(self.tensors)
        return ByteCounts(
            total=len(self.raw),
            header=HEADER_BYTES,
            directory=directory,
            weights=groups["weights"],
            biases=groups["biases"],
            requantization=groups["requantization"],
        )


class Entry(NamedTuple):
    dtype: int
    shape: tuple[int, ...]
    start: int = 0
    size: int = 0


def _check_header(h: Header) -> None:
    if (
        not isinstance(h, Header)
        or not isinstance(h.cem, CemConfig)
        or not all(
            type(v) is int
            for v in (
                h.flags,
                h.img_size,
                h.latent_dim,
                h.action_dim,
                h.action_block,
                h.horizon,
                h.cem_seed,
            )
        )
        or h.flags & ~7
        or not 1 <= h.latent_dim <= 192
        or not 0 <= h.cem_seed < 2**64
        or (h.img_size, h.action_dim, h.action_block, h.horizon) != (64, 2, 5, 5)
        or not valid_cem(h.cem.samples, h.cem.elites, h.cem.iters, h.cem.init_std, h.cem.min_std)
    ):
        fail("E_FORMAT", "header")
    for pair in (h.action_mean_q16, h.action_std_q16):
        if (
            not isinstance(pair, tuple)
            or len(pair) != 2
            or not all(type(v) is int and -(2**31) <= v < 2**31 for v in pair)
        ):
            fail("E_FORMAT", "scaler")
    for mean, std in zip(h.action_mean_q16, h.action_std_q16, strict=True):
        bound = (32767 * std + 4096) // 8192
        if std <= 0 or mean - bound < -(2**31) or mean + bound >= 2**31:
            fail("E_FORMAT", "scaler")


def _inventory(header: Header, entries: Mapping[str, Entry]) -> list[str]:
    """Infer widths only from the leading axes. Check every other axis against the graph."""

    def width(name: str, limit: int) -> int:
        value = entries.get(name + ".w")
        if value is None or not value.shape or not 1 <= value.shape[0] <= limit:
            fail("E_FORMAT", "width")
        return value.shape[0]

    d = header.latent_dim
    h = width("pred.fc0", 512)
    layers: dict[str, tuple[int, ...]] = {}
    channels = 3
    for i in range(4):
        name = f"enc.conv{i}"
        out = width(name, 128)
        layers[name] = (out, channels, 3, 3)
        channels = out
    layers.update(
        {
            "enc.fc": (d, 16 * channels),
            "pred.fc0": (h, d + 10),
            "pred.fc1": (h, h),
            "pred.fc2": (d, h),
        }
    )
    if header.has_proposal:
        p = width("prop.fc0", 256)
        layers.update({"prop.fc0": (p, 2 * d), "prop.fc1": (50, p)})
    expected: dict[str, Entry] = {}
    for name, shape in layers.items():
        expected[name + ".w"] = Entry(I4 if header.flags & FLAG_INT4 else I8, shape)
        for suffix in ("b", "mult", "shift"):
            expected[name + "." + suffix] = Entry(I32, (1 if suffix == "shift" else shape[0],))
    expected["pred.act.mult"] = expected["pred.act.shift"] = Entry(I32, (1,))
    if expected.keys() != entries.keys() or any(
        type(entries[k].dtype) is not int or entries[k][:2] != v[:2] for k, v in expected.items()
    ):
        fail("E_FORMAT", "inventory")
    return list(expected)


def _size(dtype: int, shape: tuple[int, ...]) -> int:
    if not 1 <= len(shape) <= 4 or any(n <= 0 or n > 65535 for n in shape):
        fail("E_FORMAT", "shape")
    n = math.prod(shape)
    size = {I8: n, I4: (n + 1) // 2, I32: 4 * n}.get(dtype)
    if size is None or size > MAX_FILE:
        fail("E_FORMAT", "size")
    return size


def _check_values(name: str, tensor: Tensor) -> None:
    a = tensor.data
    if a.dtype != (np.int32 if tensor.dtype == I32 else np.int8):
        fail("E_FORMAT", "storage")
    if tensor.dtype != I32:
        bound = 7 if tensor.dtype == I4 else 127
        if np.any(a < -bound) or np.any(a > bound):
            fail("E_FORMAT", "weight")
    elif name.endswith(".mult") and (np.any(a <= 0) or np.any(a >= 1 << MULT_BITS)):
        fail("E_FORMAT", "multiplier")
    elif name.endswith(".shift") and (np.any(a < 0) or np.any(a > MAX_SHIFT)):
        fail("E_FORMAT", "shift")


def _pack(tensor: Tensor) -> bytes:
    _check_values("", tensor)
    flat = tensor.data.reshape(-1)
    if tensor.dtype == I8:
        return flat.tobytes()
    if tensor.dtype == I32:
        return flat.astype("<i4", copy=False).tobytes()
    if tensor.dtype != I4:
        fail("E_FORMAT", "dtype")
    nibbles = flat.astype(np.uint8) & 15
    packed = nibbles[::2].copy()
    packed[: len(nibbles) // 2] |= nibbles[1::2] << 4
    return packed.tobytes()


def _unpack(dtype: int, shape: tuple[int, ...], blob: bytes) -> Values:
    if len(blob) != _size(dtype, shape):
        fail("E_FORMAT", "size")
    flat: Values
    if dtype == I4:
        raw = np.frombuffer(blob, np.uint8)
        count = math.prod(shape)
        if count % 2 and blob[-1] & 0xF0:
            fail("E_FORMAT", "tail")
        nibbles = np.stack([raw & 15, raw >> 4], axis=1).reshape(-1)[:count]
        values = ((nibbles.astype(np.int16) ^ 8) - 8).astype(np.int8)
        flat = np.frombuffer(values.tobytes(), np.int8)
    elif dtype == I8:
        flat = np.frombuffer(blob, np.int8)
    else:
        flat = np.frombuffer(blob, "<i4")
    return flat.reshape(shape)


def serialize(header: Header, tensors: Mapping[str, Tensor]) -> bytes:
    _check_header(header)
    if len(tensors) != (42 if header.has_proposal else 34) or any(
        not isinstance(t, Tensor) or not isinstance(t.data, np.ndarray) for t in tensors.values()
    ):
        fail("E_FORMAT", "tensors")
    order = _inventory(header, {k: Entry(t.dtype, t.data.shape) for k, t in tensors.items()})
    directory, payload = bytearray(), bytearray()
    for name in order:
        tensor = tensors[name]
        _check_values(name, tensor)
        blob = _pack(tensor)
        shape = tensor.data.shape
        entry = bytearray(ENTRY_BYTES)
        entry[: len(name)] = name.encode("ascii")
        entry[24], entry[25] = len(shape), tensor.dtype
        struct.pack_into("<4H", entry, 26, *shape, *([1] * (4 - len(shape))))
        struct.pack_into("<2I", entry, 34, len(payload), len(blob))
        directory += entry
        payload += blob
    if HEADER_BYTES + len(directory) + len(payload) > MAX_FILE:
        fail("E_LIMIT", "model")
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


def _digest(raw: bytes | bytearray) -> bytes:
    return hashlib.sha256(raw[:16] + raw[48:]).digest()


def _directory(raw: bytes, payload_at: int) -> dict[str, Entry]:
    entries: dict[str, Entry] = {}
    for at in range(HEADER_BYTES, payload_at, ENTRY_BYTES):
        slot = raw[at : at + ENTRY_BYTES]
        key, sep, padding = slot[:NAME_BYTES].partition(b"\0")
        rank, dtype = slot[24:26]
        if (
            not key
            or not sep
            or not key.isascii()
            or any(padding)
            or any(slot[42:])
            or not 1 <= rank <= 4
        ):
            fail("E_FORMAT", "entry")
        name = key.decode("ascii")
        dims = struct.unpack_from("<4H", slot, 26)
        shape = dims[:rank]
        start, size = struct.unpack_from("<2I", slot, 34)
        if name in entries or any(n != 1 for n in dims[rank:]) or size != _size(dtype, shape):
            fail("E_FORMAT", "directory")
        entries[name] = Entry(dtype, shape, start, size)
    cursor = 0
    for entry in sorted(entries.values(), key=lambda e: e.start):
        if entry.start != cursor:
            fail("E_FORMAT", "partition")
        cursor += entry.size
    if cursor != len(raw) - payload_at:
        fail("E_FORMAT", "partition")
    return entries


def parse(raw: bytes) -> JepaFile:
    if not isinstance(raw, bytes):
        fail("E_INPUT", "bytes")
    if len(raw) > MAX_FILE:
        fail("E_LIMIT", "model")
    if len(raw) < HEADER_BYTES or raw[:4] != MAGIC:
        fail("E_FORMAT", "magic")
    version, flags, offset, payload_bytes = struct.unpack_from("<2H2I", raw, 4)
    seed, count, init_std, min_std = struct.unpack_from("<Q3H", raw, 64)
    payload_at = HEADER_BYTES + count * ENTRY_BYTES
    if (
        version != VERSION
        or flags & ~7
        or offset != HEADER_BYTES
        or count != (42 if flags & FLAG_PROPOSAL else 34)
        or len(raw) != payload_at + payload_bytes
    ):
        fail("E_FORMAT", "envelope")
    if _digest(raw) != raw[16:48]:
        fail("E_INTEGRITY", "model")
    img, d, adim, block, horizon, s, k, i = struct.unpack_from("<8H", raw, 48)
    if any(raw[78:80]) or any(raw[96:128]) or not valid_cem(s, k, i, init_std, min_std):
        fail("E_FORMAT", "header")
    mx, my, sx, sy = struct.unpack_from("<4i", raw, 80)
    header = Header(
        flags,
        img,
        d,
        adim,
        block,
        horizon,
        CemConfig(s, k, i, init_std, min_std),
        seed,
        (mx, my),
        (sx, sy),
    )
    _check_header(header)
    entries = _directory(raw, payload_at)
    order = _inventory(header, entries)
    tensors = {}
    for name in order:
        entry = entries[name]
        start = payload_at + entry.start
        value = _unpack(entry.dtype, entry.shape, raw[start : start + entry.size])
        tensor = Tensor(entry.dtype, value)
        _check_values(name, tensor)
        tensors[name] = tensor
    return JepaFile(header, MappingProxyType(tensors), raw)


def load(path: str | Path) -> JepaFile:
    try:
        with Path(path).open("rb") as stream:
            return parse(stream.read(MAX_FILE + 1))
    except OSError as error:
        raise FileFailure("E_IO", "model") from error
