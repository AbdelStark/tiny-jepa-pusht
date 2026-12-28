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


def test_without_proposal_drops_only_the_proposal():
    _, file = export_random()
    bare = file.without_proposal()
    assert file.header.has_proposal and not bare.header.has_proposal
    assert set(file.tensors) - set(bare.tensors) == {k for k in file.tensors if "prop." in k}
