import io
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from jepa_pusht import acquisition as net
from jepa_pusht import cli
from jepa_pusht import errors as e
from jepa_pusht import provenance as p
from jepa_pusht.pipeline import Stage, progress


@pytest.mark.parametrize("code", e.MESSAGES)
def test_stable_codes(code):
    with pytest.raises(e.StageError) as caught:
        e.fail(code, "/secret?key")
    err = caught.value
    assert e.classify(err) is err and isinstance(err, ValueError | OSError | RuntimeError)
    assert err.status == {"E_USAGE": 2, "E_CANCELLED": 130}.get(code, 1)
    assert err.record("data") == dict(
        schema=1,
        kind="error",
        stage="data",
        field=None,
        message=e.MESSAGES[code],
        retryable=False,
        run_id=None,
        code=code,
    )


@pytest.mark.parametrize(
    "argv",
    [
        "eval m --tasks test --n 1",
        "eval teacher --workers 1",
        "eval no-op --seed 42",
        "eval ../secret",
        "eval gate",
        "eval x --label teacher",
        "eval x --n 1 --label a --label=b",
        "eval x --seed 16777216 --label t",
        "eval x --execute-blocks 0 --label t",
        "eval x --n 0 --label t",
        "eval x --n 51 --label t",
        "label --shards 67",
        "train t --shards 0",
        "export x --cem 1 1 0",
        "eval x --cem 20 2 --label t",
        "eval x --cem 2 2 0 0 --label t",
        "eval x --work path",
        "demo x --n -1",
        "demo x --n 51",
        "report --che",
        "gate --check",
        "export z --cem 1024 2 17",
        "export x --cem 20 2 0 1",
        "eval x --seed 1_000 --label test",
    ],
)
def test_bad_flags_are_preflight(argv, capsys):
    assert cli.main(argv.split()) == 2
    streams = capsys.readouterr()
    assert (
        not streams.out
        and json.loads(streams.err)["code"] == "E_USAGE"
        and "secret" not in streams.err
    )


def test_defaults_and_lazy_help(tmp_path):
    for line in (
        "data",
        "label",
        "train configs/z96_int8.toml",
        "export z96_int8",
        "gate",
        "fixture",
        "report --check",
        "demo x",
        "eval teacher",
        "eval no-op",
    ):
        assert cli.parse_args(line.split()).command == line.split()[0]
    v = cli.parse_args(["eval", "x", "--tasks", "dev"])
    assert (v.n, v.seed, v.execute_blocks, v.workers, v.cem) == (200, 42, 5, 4, None)
    cmd = "import sys; sys.modules['torch']=None; from jepa_pusht.cli import main; raise SystemExit(main(['--help']))"
    result = subprocess.run(
        [sys.executable, "-c", cmd], cwd=tmp_path, text=True, capture_output=True, check=True
    )
    assert "jepa-pusht" in result.stdout and not result.stderr
    with pytest.raises(e.Invalid, match="E_CONFIG"):
        p.resolve_root(tmp_path)
    for marker in ("Makefile", "python/pyproject.toml", "rust/Cargo.toml"):
        path = tmp_path / marker
        path.parent.mkdir(exist_ok=True)
        path.touch()
    assert p.resolve_root(tmp_path / "rust" / "nested") == tmp_path.resolve()


@pytest.mark.parametrize(
    "failure,code,status",
    [
        (RuntimeError("secret"), "E_INTERNAL", 1),
        (OSError("/secret"), "E_IO", 1),
        (KeyboardInterrupt(), "E_CANCELLED", 130),
        (ImportError("secret"), "E_DEPENDENCY", 1),
        (None, None, 0),
    ],
)
def test_streams(capfd, tmp_path, monkeypatch, failure, code, status):
    def dispatch(args, stage):
        progress("check", 1, 1, "preflight")
        stage.begin({"foo": 1}, [], p.describe_host("integer", 1, 1))
        os.write(1, b"secret")
        os.write(2, b"secret")
        progress("task", 1, 2, "secret/path")
        progress("task", 2, 2, "é" * 400)
        if failure:
            raise failure
        return []

    monkeypatch.setattr(cli, "dispatch", dispatch)
    assert cli.main(["--work", str(tmp_path), "data"]) == status
    out, err = capfd.readouterr()
    assert "secret" not in out + err
    rows = list(map(json.loads, err.splitlines()))
    assert rows[0]["event"] == "start" and rows[0]["run_id"]
    assert all(r["run_id"] == rows[0]["run_id"] for r in rows)
    assert [r["seq"] for r in rows[:3]] == [0, 1, 2]
    assert len(rows[2]["message"].encode()) == 512
    assert [r["elapsed_ms"] for r in rows[:3]] == sorted(r["elapsed_ms"] for r in rows[:3])
    if code:
        assert not out and rows[-1]["code"] == code
        assert not list(tmp_path.rglob("manifest.json"))
    else:
        assert json.loads(out)["kind"] == "complete" and len(out.splitlines()) == 1
        assert rows[-1]["event"] == "finish" and rows[-1]["seq"] == 3
        assert len(list(tmp_path.rglob("manifest.json"))) == 1


def test_cleanup_warns_before_original_failure(tmp_path, monkeypatch, capfd):
    def dispatch(args, stage):
        stage.begin({}, [], p.describe_host("integer", 1, 1))
        with monkeypatch.context() as mp:
            mp.setattr(Path, "unlink", Mock(side_effect=OSError("private cleanup detail")))
            with p.reservation(tmp_path / "receipt"):
                raise e.Invalid("E_DATA", "sequence")

    monkeypatch.setattr(cli, "dispatch", dispatch)
    assert cli.main(["--work", str(tmp_path), "data"]) == 1
    out, err = capfd.readouterr()
    assert not out and "private" not in err
    start, warning, failure = map(json.loads, err.splitlines())
    assert warning["event"] == "warning" and warning["code"] == "E_IO"
    assert failure["kind"] == "error" and failure["code"] == "E_DATA"
    assert start["run_id"] == warning["run_id"] == failure["run_id"]
    assert not list(tmp_path.rglob("manifest.json"))
    assert e.CLEANUP_WARNING.get() is None


def test_clock_skew_and_redaction(tmp_path, monkeypatch):
    from jepa_pusht import pipeline

    clock = iter(["2026-04-04T00:00:00Z", "2026-04-03T00:00:00Z", "2026-04-02T00:00:00Z"])
    monkeypatch.setattr(pipeline, "utc_now", lambda: next(clock))
    out = io.StringIO()
    stage = Stage(tmp_path, tmp_path, "gate", out)
    for msg in ("access_token=marker", "Bearer marker", "report\nmarker"):
        stage.emit("progress", msg, unit="check", index=stage.seq + 1, count=3)
    records = [json.loads(line) for line in out.getvalue().splitlines()]
    assert all(r["message"] == "detail omitted" for r in records)
    for a, b in itertools.pairwise(records):
        assert a["at"] > b["at"]
        assert 0 <= a["elapsed_ms"] <= b["elapsed_ms"]
        assert b["seq"] == a["seq"] + 1


def test_identity_and_strict_readers(tmp_path):
    raw = p.encode({"schema": 1, "kind": "test", "value": 2})
    assert raw == b'{"kind":"test","schema":1,"value":2}\n'
    assert p.digest(p.decode(raw)) == p.sha256_bytes(raw[:-1])
    for bad in (
        b"\xef\xbb\xbf{}",
        b'{"f":1,"f":2}',
        b'{"a":NaN}',
        b"[Infinity]",
        b"1e500",
        b"\xff",
    ):
        with pytest.raises(e.Invalid, match="E_SCHEMA"):
            p.decode(bad)
    for bad in (True, 1, "01", "-1", "1.0", str(2**64)):
        with pytest.raises(e.Invalid, match="E_SCHEMA"):
            p.seed_u64(bad)
    assert p.seed_u64(str(2**64 - 1)) == 2**64 - 1

    def begin(name, seed=5, precision="bf16", parents=()):
        s = Stage(p.resolve_root(Path.cwd()), tmp_path / name, "label", io.StringIO())
        return s.begin({"seed": seed}, list(parents), p.describe_host(precision, 1, 1))

    first = begin("a")
    assert begin("b")["run_id"] == first["run_id"]
    for value in (
        begin("c", seed=6),
        begin("d", precision="f32"),
        begin("e", parents=[p.byte_ref(b"x", "a")]),
    ):
        assert value["run_id"] != first["run_id"]
    for change in (
        {"schema": True},
        {"unknown": 1},
        {"commit": ""},
        {"dirty": 1},
        {"created": "2026-1-1T00:00:00Z"},
        {"run_id": "0" * 64},
    ):
        with pytest.raises(e.Invalid):
            p.validate_manifest(first | change)


def test_atomic_files_directories_and_aliases(tmp_path, monkeypatch):
    src = tmp_path / "src"
    src.write_bytes(b"old")
    with p.reservation(src), pytest.raises(e.ExecutionError, match="E_BUSY"):
        p.write_bytes(src, b"bad")
    with pytest.raises(e.ExecutionError, match="E_BUSY"):
        p.write_bytes(src, b"bad", replace=False)
    with monkeypatch.context() as mp:
        mp.setattr(os, "replace", Mock(side_effect=OSError("disk")))
        with pytest.raises(OSError), p.sibling(src) as partial:
            partial.write_bytes(b"bad")
    assert src.read_bytes() == b"old" and list(tmp_path.iterdir()) == [src]
    with pytest.raises(RuntimeError), p.new_directory(tmp_path / "run") as tmp:
        (tmp / "bad").touch()
        raise RuntimeError("no")
    assert not (tmp_path / "run").exists()
    (tmp_path / "alias").hardlink_to(src)
    (tmp_path / "outside").symlink_to(tmp_path.parent)
    for bad in ("alias", "outside/a", "a/../b", "./x", "a//b", "a\\b", "/tmp/x", "x:foo", "x?y"):
        with pytest.raises(e.Invalid, match="E_CONFIG"):
            p.resolve_output(tmp_path, bad)
    with pytest.raises(e.Invalid, match="E_CONFIG"):
        cli.work_directory(tmp_path, tmp_path / "python" / "abc")


def test_interrupted_sync_and_lock_recovery(tmp_path, monkeypatch):
    dest = tmp_path / "receipt.json"
    dest.write_bytes(b"old")
    with monkeypatch.context() as mp:
        mp.setattr(p.os, "fsync", Mock(side_effect=OSError("disk full")))
        with pytest.raises(OSError, match="disk full"):
            p.write_bytes(dest, b"new")
    assert dest.read_bytes() == b"old"
    with monkeypatch.context() as mp:
        mp.setattr(p, "sync_dir", Mock(side_effect=OSError("directory sync")))
        with pytest.raises(OSError, match="directory sync"):
            p.write_bytes(dest, b"new")
    assert dest.read_bytes() == b"new"
    with monkeypatch.context() as mp:
        mp.setattr(Path, "unlink", Mock(side_effect=OSError("cleanup")))
        with pytest.raises(RuntimeError, match="primary"), p.reservation(dest):
            raise RuntimeError("primary")
    with pytest.raises(e.ExecutionError, match="E_BUSY"):
        p.write_bytes(dest, b"must not replace")
    lock = tmp_path / ".receipt.json.lock"
    assert lock.read_text().strip() == str(os.getpid())
    lock.unlink()
    p.write_bytes(dest, b"new", replace=False)
    assert list(tmp_path.iterdir()) == [dest]


def test_acquisition_cache_and_retries(tmp_path, monkeypatch):
    path = tmp_path / "cache"
    url = "https://huggingface.co/path"
    good = p.sha256_bytes(b"ok")
    calls = []
    waits = []

    def transient(url, partial, h, n, deadline):
        calls.append(url)
        if len(calls) < 3:
            raise e.FileFailure("E_FETCH", "http", transient=True)
        partial.write_bytes(b"ok")

    monkeypatch.setattr(net, "_receive", transient)
    monkeypatch.setattr(net.time, "sleep", waits.append)
    for _ in range(2):
        assert net.fetch_verified(url, path, good, 2) == path
    assert waits == [1, 2] and len(calls) == 3
    with p.reservation(path), pytest.raises(e.ExecutionError, match="E_BUSY"):
        net.fetch_verified(url, path, good, 2)
    timeout = Mock(side_effect=TimeoutError())
    monkeypatch.setattr(net, "_receive", timeout)
    with pytest.raises(e.FileFailure, match="E_FETCH") as caught:
        net.fetch_verified(url, path, "0" * 64, 2)
    assert timeout.call_count == 3 and caught.value.retryable and path.read_bytes() == b"ok"
    monkeypatch.setattr(net.socket, "getaddrinfo", lambda *a, **kw: [(None, ("127.0.0.1", 443))])
    with pytest.raises(e.FileFailure, match="E_FETCH"):
        net._public_address("bad.invalid")


@pytest.mark.parametrize(
    "body,status,code",
    [
        (b"a", 200, "E_INTEGRITY"),
        (b"abc", 200, "E_INTEGRITY"),
        (b"cc", 200, "E_INTEGRITY"),
        (b"", 302, "E_FETCH"),
        (b"", 404, "E_FETCH"),
        (b"", 500, "E_FETCH"),
    ],
)
def test_stream_validation(tmp_path, monkeypatch, body, status, code):
    from unittest.mock import MagicMock

    monkeypatch.setattr(net, "_public_address", lambda host: "1.1.1.1")
    monkeypatch.setattr(net.socket, "create_connection", MagicMock())
    monkeypatch.setattr(net.ssl, "create_default_context", MagicMock())
    conn = MagicMock()
    monkeypatch.setattr(net.http.client, "HTTPSConnection", lambda *a, **kw: conn)
    response = conn.getresponse.return_value.__enter__.return_value
    response.getheader.return_value = "http://bad.invalid" if status == 302 else None
    response.status = status
    response.isclosed.return_value = False
    response.read1.side_effect = [body, b""]
    with pytest.raises(e.StageError, match=code):
        net._receive(
            "https://huggingface.co/file",
            tmp_path / "p",
            p.sha256_bytes(b"ab"),
            2,
            net.time.monotonic() + 2,
        )
    conn.close.assert_called_once()
