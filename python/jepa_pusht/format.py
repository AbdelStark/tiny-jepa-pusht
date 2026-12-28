from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np

from jepa_pusht.pack import nbytes_i4, pack_i4, unpack_i4
from jepa_pusht.sha256 import sha256_bytes
from jepa_pusht.spec import (
    DTYPE_I4,
    DTYPE_I8,
    DTYPE_I32,
    FLAG_INT4,
    FLAG_PROPOSAL,
    FLAG_SMOKE,
    HEADER_BYTES,
    MAGIC,
    NAME_BYTES,
    TENSOR_ENTRY_BYTES,
    VERSION,
)


@dataclass
class TensorRecord:
    name: str
    dtype: int
    shape: tuple[int, ...]
    data: np.ndarray


@dataclass
class JepaHeader:
    flags: int
    img_size: int
    latent_dim: int
    action_dim: int
    action_block: int
    horizon: int
    cem_samples: int
    cem_elites: int
    cem_iters: int
    cem_seed: int
    pred_hidden: int
    prop_hidden: int
    channels: tuple[int, int, int, int]
    payload_sha256: bytes = b"\x00" * 32

    @property
    def has_proposal(self) -> bool:
        return bool(self.flags & FLAG_PROPOSAL)

    @property
    def is_int4(self) -> bool:
        return bool(self.flags & FLAG_INT4)

    @property
    def is_smoke(self) -> bool:
        return bool(self.flags & FLAG_SMOKE)

    @property
    def action_span(self) -> int:
        return self.action_dim * self.action_block


@dataclass
class JepaModel:
    header: JepaHeader
    tensors: dict[str, TensorRecord] = field(default_factory=dict)
    raw: bytes = b""

    def tensor(self, name: str) -> np.ndarray:
        if name not in self.tensors:
            raise KeyError(name)
        return self.tensors[name].data

    def deployed_bytes(self) -> int:
        return len(self.raw)


def _pad_name(name: str) -> bytes:
    encoded = name.encode("utf-8")
    if len(encoded) >= NAME_BYTES:
        raise ValueError(f"tensor name too long: {name}")
    return encoded + b"\x00" * (NAME_BYTES - len(encoded))


def _read_name(raw: bytes) -> str:
    return raw.split(b"\x00", 1)[0].decode("utf-8")


def _shape4(shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    if len(shape) > 4:
        raise ValueError("tensors may have at most 4 dimensions")
    padded = list(shape) + [1] * (4 - len(shape))
    return int(padded[0]), int(padded[1]), int(padded[2]), int(padded[3])


def _numel(shape: tuple[int, ...]) -> int:
    n = 1
    for dim in shape:
        n *= int(dim)
    return n


def _encode_tensor(record: TensorRecord) -> bytes:
    flat = np.asarray(record.data).reshape(-1)
    if record.dtype == DTYPE_I8:
        return flat.astype(np.int8).tobytes()
    if record.dtype == DTYPE_I4:
        return pack_i4(flat.astype(np.int8))
    if record.dtype == DTYPE_I32:
        return flat.astype("<i4").tobytes()
    raise ValueError(f"unsupported dtype {record.dtype}")


def _decode_tensor(dtype: int, shape: tuple[int, ...], payload: bytes) -> np.ndarray:
    count = _numel(shape)
    if dtype == DTYPE_I8:
        data = np.frombuffer(payload, dtype=np.int8, count=count)
    elif dtype == DTYPE_I4:
        data = unpack_i4(payload, count)
    elif dtype == DTYPE_I32:
        data = np.frombuffer(payload, dtype="<i4", count=count)
    else:
        raise ValueError(f"unsupported dtype {dtype}")
    return np.array(data).reshape(shape)


def _tensor_nbytes(dtype: int, count: int) -> int:
    if dtype == DTYPE_I8:
        return count
    if dtype == DTYPE_I4:
        return nbytes_i4(count)
    if dtype == DTYPE_I32:
        return count * 4
    raise ValueError(f"unsupported dtype {dtype}")


def save_jepa(path: str, header: JepaHeader, tensors: list[TensorRecord]) -> bytes:
    payload_parts: list[bytes] = []
    directory = bytearray()
    offset = 0
    for record in tensors:
        blob = _encode_tensor(record)
        shape = _shape4(tuple(int(x) for x in record.data.shape))
        entry = bytearray(TENSOR_ENTRY_BYTES)
        entry[0:NAME_BYTES] = _pad_name(record.name)
        entry[NAME_BYTES] = len(record.data.shape)
        entry[NAME_BYTES + 1] = record.dtype
        struct.pack_into("<HHHH", entry, NAME_BYTES + 2, *shape)
        struct.pack_into("<II", entry, NAME_BYTES + 10, offset, len(blob))
        directory.extend(entry)
        payload_parts.append(blob)
        offset += len(blob)

    payload = b"".join(payload_parts)
    digest = sha256_bytes(payload)
    header.payload_sha256 = digest

    out = bytearray(HEADER_BYTES)
    out[0:4] = MAGIC
    struct.pack_into("<HH", out, 4, VERSION, header.flags)
    struct.pack_into("<II", out, 8, HEADER_BYTES, len(payload))
    out[16:48] = digest
    struct.pack_into(
        "<HHHHHHHH",
        out,
        48,
        header.img_size,
        header.latent_dim,
        header.action_dim,
        header.action_block,
        header.horizon,
        header.cem_samples,
        header.cem_elites,
        header.cem_iters,
    )
    struct.pack_into("<Q", out, 64, header.cem_seed)
    struct.pack_into("<HHH", out, 72, len(tensors), header.pred_hidden, header.prop_hidden)
    struct.pack_into("<HHHH", out, 78, *header.channels)
    blob = bytes(out) + bytes(directory) + payload
    with open(path, "wb") as handle:
        handle.write(blob)
    return blob


def load_jepa(path: str) -> JepaModel:
    with open(path, "rb") as handle:
        raw = handle.read()
    return parse_jepa(raw)


def parse_jepa(raw: bytes) -> JepaModel:
    if len(raw) < HEADER_BYTES:
        raise ValueError("truncated .jepa header")
    if raw[0:4] != MAGIC:
        raise ValueError("not a .jepa file")
    version, flags = struct.unpack_from("<HH", raw, 4)
    if version != VERSION:
        raise ValueError(f"unsupported .jepa version {version}")
    header_bytes, payload_bytes = struct.unpack_from("<II", raw, 8)
    if header_bytes != HEADER_BYTES:
        raise ValueError("unexpected header size")
    digest = raw[16:48]
    (
        img_size,
        latent_dim,
        action_dim,
        action_block,
        horizon,
        cem_samples,
        cem_elites,
        cem_iters,
    ) = struct.unpack_from("<HHHHHHHH", raw, 48)
    cem_seed = struct.unpack_from("<Q", raw, 64)[0]
    n_tensors, pred_hidden, prop_hidden = struct.unpack_from("<HHH", raw, 72)
    channels = struct.unpack_from("<HHHH", raw, 78)
    directory_bytes = n_tensors * TENSOR_ENTRY_BYTES
    payload_offset = HEADER_BYTES + directory_bytes
    if len(raw) != payload_offset + payload_bytes:
        raise ValueError("declared .jepa size does not match file length")
    payload = raw[payload_offset:]
    if sha256_bytes(payload) != digest:
        raise ValueError("payload SHA-256 mismatch")

    header = JepaHeader(
        flags=flags,
        img_size=img_size,
        latent_dim=latent_dim,
        action_dim=action_dim,
        action_block=action_block,
        horizon=horizon,
        cem_samples=cem_samples,
        cem_elites=cem_elites,
        cem_iters=cem_iters,
        cem_seed=cem_seed,
        pred_hidden=pred_hidden,
        prop_hidden=prop_hidden,
        channels=channels,
        payload_sha256=digest,
    )
    tensors: dict[str, TensorRecord] = {}
    for index in range(n_tensors):
        entry = raw[HEADER_BYTES + index * TENSOR_ENTRY_BYTES : HEADER_BYTES + (index + 1) * TENSOR_ENTRY_BYTES]
        name = _read_name(entry[0:NAME_BYTES])
        ndim = entry[NAME_BYTES]
        dtype = entry[NAME_BYTES + 1]
        shape4 = struct.unpack_from("<HHHH", entry, NAME_BYTES + 2)
        offset, nbytes = struct.unpack_from("<II", entry, NAME_BYTES + 10)
        shape = tuple(int(x) for x in shape4[:ndim])
        expected = _tensor_nbytes(dtype, _numel(shape))
        if nbytes != expected:
            raise ValueError(f"tensor {name} nbytes mismatch")
        blob = payload[offset : offset + nbytes]
        data = _decode_tensor(dtype, shape, blob)
        tensors[name] = TensorRecord(name=name, dtype=dtype, shape=shape, data=data)
    return JepaModel(header=header, tensors=tensors, raw=raw)


def byte_accounting(model: JepaModel) -> dict[str, int]:
    weight_bytes = 0
    scale_bytes = 0
    for record in model.tensors.values():
        if record.name.endswith(".mult") or record.name.endswith(".shift"):
            scale_bytes += _tensor_nbytes(record.dtype, _numel(record.shape))
        else:
            weight_bytes += _tensor_nbytes(record.dtype, _numel(record.shape))
    directory = len(model.tensors) * TENSOR_ENTRY_BYTES
    return {
        "file_bytes": len(model.raw),
        "header_bytes": HEADER_BYTES,
        "directory_bytes": directory,
        "weight_bytes": weight_bytes,
        "requant_bytes": scale_bytes,
        "planner_metadata_bytes": HEADER_BYTES,
        "deployed_bytes": len(model.raw),
    }
