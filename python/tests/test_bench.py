import shutil
from pathlib import Path

import pytest

from checks import bench
from jepa_pusht.errors import StageError
from jepa_pusht.provenance import read_json, write_json

ROOT = Path(__file__).resolve().parents[2]


def test_statistics_keep_long_tail():
    values = [float(t) for t in range(1, 20)] + [9999.0]
    assert bench.summary(values) == dict(
        p50_ms=10.5, p95_ms=19.0, plans_per_second=20000 / sum(values)
    )
    for bad in [values[:-1], [float("inf")] * 20, [0.0] * 20, [True] * 20]:
        with pytest.raises(StageError):
            bench.summary(bad)


def test_control_is_pinned(tmp_path):
    shutil.copytree(ROOT / "fixtures", tmp_path / "fixtures")
    bench.inputs(tmp_path, bench.CONTROL)
    (tmp_path / "fixtures/white.rgb").write_bytes(bytes(12288))
    with pytest.raises(StageError):
        bench.inputs(tmp_path, bench.CONTROL)


@pytest.mark.parametrize("runtime,limit,control", [("native", 250, 180), ("wasm", 750, 550)])
def test_budgets(runtime, limit, control):
    rec = dict(p95_ms=control, plans_per_second=4.0, peak_bytes=8 << 20, module_bytes=160 << 10)
    assert bench.accepts(runtime, True, rec)
    rec.update(p95_ms=limit)
    assert not bench.accepts(runtime, True, rec)
    assert bench.accepts(runtime, False, rec)
    for k, v in (("plans_per_second", 1.0), ("p95_ms", limit + 0.001), ("peak_bytes", 2**30)):
        assert not bench.accepts(runtime, False, {**rec, k: v})
    if runtime == "wasm":
        assert not bench.accepts(runtime, False, {**rec, "module_bytes": 1 + (160 << 10)})


def test_retain_full_repeat_and_reject_changed_plan(tmp_path, monkeypatch):
    ext = dict(address_bits=64, logical_cpus=16, ram_bytes=48 << 30, ac_power=True, dirty=False)
    host = dict(arch="arm64")
    for k, v in [
        ("dirty", True),
        ("ac_power", False),
        ("ram_bytes", 32 << 30),
        ("logical_cpus", 8),
    ]:
        assert not bench.qualified(host, {**ext, k: v})
    assert not bench.qualified(dict(arch="x86_64"), ext)

    def context(_, runtime):
        return dict(
            schema=1,
            kind="timing",
            host=host,
            extensions=ext,
            runtime=runtime,
            runtime_sha256="b" * 64,
            module_bytes=130000,
        )

    def measure(_, runtime, model):
        calls.append((runtime, model))
        return dict(
            peak_bytes=4096,
            samples_ms=[300.0 if len(calls) == 3 else 144.0] * 20,
            runtime_sha256="b" * 64,
        )

    calls = []
    for key in ("JEPA_NATIVE_LIB", "CARGO_ENCODED_RUSTFLAGS", "RUSTFLAGS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(bench, "context", context)
    monkeypatch.setattr(bench, "measure", measure)
    monkeypatch.setattr(bench, "inputs", lambda *_: dict(plan={"hash": "c" * 64}))
    monkeypatch.setattr(bench, "validate_bundle", lambda *_a, **_k: None)
    for file in bench.MODELS.values():
        (tmp_path / file).parent.mkdir(exist_ok=True)
        (tmp_path / file).write_bytes(b"synthetic")
    dest = tmp_path / "series"
    report = bench.series(tmp_path, dest, create=True)
    assert report["qualified"] and report["passed"] and len(report["records"]) == 8
    assert len(calls) == 8 and calls[:4] == calls[4:]
    assert report == bench.series(tmp_path, dest, create=False)
    path = dest / "1/model-native.json"
    changed = read_json(path)
    changed["plan_sha256"] = "f" * 64
    write_json(path, changed)
    with pytest.raises(StageError):
        bench.series(tmp_path, dest, create=False)


def test_foreign_library_must_match_the_reviewed_native_binary(tmp_path):
    other = tmp_path / "libjepa_pusht.dylib"
    other.write_bytes(b"untimed build")
    with pytest.raises(StageError, match="runtime"):
        bench.audit_archived(ROOT, other)
