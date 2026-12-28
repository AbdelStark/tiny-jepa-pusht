import numpy as np
import pytest

from jepa_pusht.format import I4, CemConfig, Tensor, _pack, _unpack, parse, serialize
from tests.conftest import export_random


@pytest.mark.parametrize("count", [1, 2, 7, 64])
def test_int4_packing_roundtrip(count):
    values = np.random.default_rng(count).integers(-7, 8, count).astype(np.int8)
    blob = _pack(Tensor(I4, values))
    assert len(blob) == (count + 1) // 2
    np.testing.assert_array_equal(_unpack(I4, (count,), blob), values)


@pytest.mark.parametrize("bits", [4, 8])
def test_file_roundtrip(bits):
    _, file = export_random(bits)
    again = parse(serialize(file.header, file.tensors))
    assert again.raw == file.raw and again.header == file.header
    assert sum(v for k, v in file.byte_accounting().items() if k != "total") == len(file.raw)


def test_any_flipped_byte_is_detected():
    _, file = export_random()
    for at in np.linspace(0, len(file.raw) - 1, 60).astype(int):
        raw = bytearray(file.raw)
        raw[at] ^= 0x40
        with pytest.raises(ValueError):
            parse(bytes(raw))


def test_planning_budget_can_be_replaced():
    _, file = export_random()
    changed = file.with_cem(CemConfig(64, 8, 5))
    assert changed.header.cem.iters == 5 and changed.tensors.keys() == file.tensors.keys()


def test_canonical_writer_and_immutable_distinct_envelopes():
    from pathlib import Path

    from jepa_pusht.format import load
    from jepa_pusht.provenance import sha256_bytes

    root = Path(__file__).parents[2]
    for path, sha in (
        (
            "fixtures/random.jepa",
            "5a829366ebffebed6eab01b47fc7a4cc0c8511173eb29f63dae1cb474beac08b",
        ),
        ("web/model.jepa", "4984bbdf4b42c5907dd1e89ccfc99d3ebdbf761e24b6cab594e180da06aedf31"),
    ):
        pinned = root / "fixtures" / "control.jepa" if path.startswith("web/") else root / path
        model = load(pinned if pinned.exists() else root / path)
        assert serialize(model.header, dict(reversed(model.tensors.items()))) == model.raw
        assert sha256_bytes(model.raw) == sha
        with pytest.raises(TypeError):
            model.tensors["unknown"] = None
        with pytest.raises(ValueError):
            model["enc.fc.w"].setflags(write=True)


def test_unpack_odd_tail_and_signed_range():
    assert _pack(Tensor(I4, np.array([-7, 7, -1], np.int8))) == bytes.fromhex("790f")
    with pytest.raises(ValueError):
        _pack(Tensor(I4, np.array([-128], np.int8)))
    with pytest.raises(ValueError):
        _unpack(I4, (3,), bytes.fromhex("791f"))


def test_reject_invalid_header_and_writes(tmp_path):
    from dataclasses import replace

    from jepa_pusht.format import MAX_FILE, load

    _, model = export_random()
    for change in (
        {"action_mean_q16": (0, 2**31 - 1)},
        {"action_std_q16": (0, 2)},
        {"latent_dim": True},
        {"flags": 12},
        {"cem_seed": -1},
    ):
        with pytest.raises(ValueError, match="E_FORMAT"):
            serialize(replace(model.header, **change), model.tensors)
    tensors = dict(model.tensors)
    tensors["pred.fc0.w"] = replace(tensors["pred.fc0.w"], data=model["pred.fc0.w"].T)
    with pytest.raises(ValueError, match="E_FORMAT"):
        serialize(model.header, tensors)
    path = tmp_path / "large"
    with path.open("wb") as stream:
        stream.truncate(MAX_FILE + 1)
    with pytest.raises(RuntimeError, match="E_LIMIT"):
        load(path)
