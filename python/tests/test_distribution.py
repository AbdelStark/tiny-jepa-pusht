import shutil
from pathlib import Path

import pytest

from jepa_pusht.distribution import INVENTORY, check_staged_notices, cleared, inventory
from jepa_pusht.errors import StageError
from jepa_pusht.provenance import read_json, write_json


@pytest.fixture
def tree(tmp_path):
    project = Path(__file__).resolve().parents[2]
    for name in (
        "LICENSE",
        "NOTICE",
        INVENTORY,
        "rust/Cargo.lock",
        "web/tasks.json",
        "web/jepa_pusht.wasm",
    ):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(project / name, tmp_path / name)
    doc = read_json(tmp_path / INVENTORY)
    for row in doc["assets"]:
        row.update(redistribute=False, reviewed_by="")
    write_json(tmp_path / INVENTORY, doc)
    return tmp_path


def test_pending_is_not_authorization(tree, tmp_path):
    doc = read_json(tree / INVENTORY)
    assert not cleared(tree)
    doc["assets"].pop()
    write_json(tree / INVENTORY, doc)
    with pytest.raises(StageError):
        inventory(tree)


def test_missing_or_changed_notice(tree):
    distribution = tree / "unpacked"
    distribution.mkdir()
    for name in ("LICENSE", "NOTICE"):
        shutil.copyfile(tree / name, distribution / name)
    check_staged_notices(tree, distribution)
    (distribution / "NOTICE").write_text("missing")
    with pytest.raises(StageError):
        check_staged_notices(tree, distribution)
    (tree / "NOTICE").unlink()
    with pytest.raises(StageError):
        inventory(tree)


@pytest.mark.parametrize(
    "asset", ["work/teacher", "web/tasks.json", "models/z96_int8.jepa", "models/z96_motion.jepa"]
)
def test_unreviewed_claim(tree, asset):
    doc = read_json(tree / INVENTORY)
    row = next(x for x in doc["assets"] if x["asset"] == asset)
    row.update(redistribute=True, reviewed_by="")
    write_json(tree / INVENTORY, doc)
    with pytest.raises(StageError):
        inventory(tree)


@pytest.mark.parametrize(
    "artifact",
    [
        "results/orphan.json",
        "models/gate.json",
        "models/z96_int8.jepa",
        "models/z96_motion.jepa",
        "web/bundle.json",
    ],
)
def test_empty_checkout_rejects_partial_release(tree, artifact):
    from checks.evidence import check

    assert check(tree).startswith("No research candidate")
    write_json(tree / artifact, dict(schema=1, kind="bundle", status="released"))
    with pytest.raises(StageError):
        check(tree)
