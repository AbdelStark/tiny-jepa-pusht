from pathlib import Path

import numpy as np

from jepa_pusht.format import byte_accounting, load_jepa, parse_jepa
from jepa_pusht.pack import pack_i4, unpack_i4
from jepa_pusht.smoke import export_smoke
from jepa_pusht.spec import LEWM_WEIGHTS_BYTES


def test_int4_pack_roundtrip() -> None:
    values = np.array([-8, -1, 0, 7, 3, -4], dtype=np.int8)
    packed = pack_i4(values)
    restored = unpack_i4(packed, values.size)
    assert np.array_equal(restored, values)


def test_smoke_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "smoke.jepa"
    blob = export_smoke(str(path))
    model = load_jepa(str(path))
    assert model.raw == blob
    assert model.header.is_smoke
    assert model.header.latent_dim == 32
    assert "enc.conv0.w" in model.tensors
    parsed = parse_jepa(blob)
    assert parsed.header.payload_sha256 == model.header.payload_sha256


def test_honest_byte_accounting(tmp_path: Path) -> None:
    path = tmp_path / "smoke.jepa"
    export_smoke(str(path))
    model = load_jepa(str(path))
    accounting = byte_accounting(model)
    assert accounting["deployed_bytes"] == path.stat().st_size
    assert accounting["file_bytes"] == accounting["deployed_bytes"]
    assert accounting["deployed_bytes"] * 100 < LEWM_WEIGHTS_BYTES
    assert accounting["weight_bytes"] > 0
    assert accounting["requant_bytes"] > 0


def test_int4_smaller_than_int8(tmp_path: Path) -> None:
    int8_path = tmp_path / "int8.jepa"
    int4_path = tmp_path / "int4.jepa"
    export_smoke(str(int8_path), bits=8)
    export_smoke(str(int4_path), bits=4)
    assert int4_path.stat().st_size < int8_path.stat().st_size
    model = load_jepa(str(int4_path))
    assert model.header.is_int4
