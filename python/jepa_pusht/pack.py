import numpy as np


def pack_i4(values: np.ndarray) -> bytes:
    flat = np.asarray(values, dtype=np.int8).reshape(-1)
    if flat.size == 0:
        return b""
    if np.any(flat < -8) or np.any(flat > 7):
        raise ValueError("int4 values must be in [-8, 7]")
    if flat.size % 2 == 1:
        flat = np.concatenate([flat, np.zeros(1, dtype=np.int8)])
    lo = flat[0::2].astype(np.uint8) & 0x0F
    hi = flat[1::2].astype(np.uint8) & 0x0F
    packed = lo | (hi << 4)
    return packed.tobytes()


def unpack_i4(data: bytes, count: int) -> np.ndarray:
    packed = np.frombuffer(data, dtype=np.uint8)
    out = np.empty(packed.size * 2, dtype=np.int8)
    lo = packed & 0x0F
    hi = (packed >> 4) & 0x0F
    out[0::2] = np.where(lo >= 8, lo.astype(np.int16) - 16, lo).astype(np.int8)
    out[1::2] = np.where(hi >= 8, hi.astype(np.int16) - 16, hi).astype(np.int8)
    if count > out.size:
        raise ValueError("int4 payload shorter than declared tensor")
    return out[:count].copy()


def nbytes_i4(count: int) -> int:
    return (count + 1) // 2
