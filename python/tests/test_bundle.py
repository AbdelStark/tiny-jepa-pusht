import copy
import shutil
from pathlib import Path

import pytest

from jepa_pusht import bundle
from jepa_pusht.errors import StageError
from jepa_pusht.provenance import read_json, write_json

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def web(tmp_path):
    return shutil.copytree(ROOT / "web", tmp_path / "web")


def test_reviewed_input_and_exact_selection(web):
    item = bundle.validate_bundle(web, root=ROOT)
    rows = bundle.validate_tasks(read_json(web / "tasks.json"))
    assert len(rows) == len({r["id"] for r in rows}) == 50
    assert rows[0]["id"] == 9138076
    assert item["tasks"]["sha256"] == bundle.TASKS_SHA


@pytest.mark.parametrize(
    "entry", ["model", "module", "tasks", "metadata", "missing", "status", "limit", "path", "smoke"]
)
def test_failed_asset(web, entry):
    path = web / "bundle.json"
    item = read_json(path)
    if entry in bundle.FILES:
        (web / bundle.FILES[entry]).write_bytes(b"bad")
    if entry == "metadata":
        path.write_bytes(b" " * 65537)
    if entry == "missing":
        path.unlink()
    if entry in ("status", "smoke"):
        item.update(
            status="released" if entry == "status" else "fixture",
            gate_sha256=None,
            registry_sha256=None,
        )
        write_json(path, item)
    if entry == "limit":
        item["tasks"]["size"] = 65537
        write_json(path, item)
    if entry == "path":
        item["tasks"]["path"] = "../web/tasks.json"
        write_json(path, item)
    with pytest.raises(StageError):
        bundle.validate_bundle(web)


def test_tasks_and_angle(web):
    data = read_json(web / "tasks.json")
    data["rows"][0]["start"][0] = -71.0
    bundle.validate_tasks(data)
    for value in (float("nan"), float("inf"), -0.01, 6.3, 1):
        obj = copy.deepcopy(data)
        obj["rows"][0]["start"][4] = value
        with pytest.raises(StageError):
            bundle.validate_tasks(obj)
    data["rows"][1]["id"] = data["rows"][0]["id"]
    with pytest.raises(StageError):
        bundle.validate_tasks(data)


def test_publish_is_recoverable(web, monkeypatch):
    root = web.parent
    meta = read_json(web / "bundle.json")
    commit = meta["runtime_commit"]
    monkeypatch.setattr(bundle, "runtime_commit", lambda _: commit)
    updates = {"model.jepa": (ROOT / "fixtures/random.jepa").read_bytes()}
    before = {p.name: p.read_bytes() for p in web.iterdir() if p.is_file()}
    with pytest.raises(StageError):
        bundle.install(root, {"tasks.json": b"[]"}, "candidate", commit)
    real = bundle.os.replace

    def crash(src, dst):
        if dst == web and src.name == "web":
            raise OSError("interruption")
        return real(src, dst)

    with monkeypatch.context() as mp:
        mp.setattr(bundle.os, "replace", crash)
        with pytest.raises(OSError):
            bundle.install(root, updates, "fixture", commit)
    assert before == {p.name: p.read_bytes() for p in web.iterdir() if p.is_file()}
    bundle.install(root, updates, "fixture", commit)
    assert bundle.validate_bundle(web)["status"] == "fixture"
    backup = root / "build/previous-web"
    assert bundle.validate_bundle(backup) == meta
    shutil.rmtree(web)
    assert bundle._recover(root) == web
    assert bundle.validate_bundle(web) == meta
