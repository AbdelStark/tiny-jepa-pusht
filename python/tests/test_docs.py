import shutil
from pathlib import Path

import pytest

from checks import docs
from jepa_pusht.errors import StageError

ROOT = Path(__file__).resolve().parents[2]


def test_document_failures(tmp_path):
    api = (ROOT / docs.API).read_text()
    with pytest.raises(StageError):
        docs.replay(ROOT, api.replace("117440352", "117440351"))
    with pytest.raises(StageError):
        docs.headings("# A\n## A!\n")
    for command in ("`make lint nonexistent`", "uv run --frozen jepa-pusht missing"):
        with pytest.raises(ValueError):
            docs.commands(command, {"lint"})
    content = next((ROOT / "docs/rfcs").glob("RFC-0001*.md")).read_text()
    for before in ("- Status: Accepted", "## Drawbacks"):
        with pytest.raises(StageError):
            docs.rfc(content.replace(before, ""), 1)
    source = tmp_path / "page.md"
    source.write_text("# Title\n")
    for url in ("page.md#unknown", "../outside.md", "missing.md"):
        with pytest.raises(ValueError):
            docs.links(tmp_path, source, f"[a]({url})", {source: {"title"}})


def test_deterministic_docs_and_versions(tmp_path, monkeypatch):
    docs.versions(ROOT)
    for name in (
        "NOTICE",
        "LICENSE",
        "CITATION.cff",
        "docs/distribution.json",
        "python/pyproject.toml",
        "rust/Cargo.toml",
    ):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        shutil.copyfile(ROOT / name, tmp_path / name)
    monkeypatch.setattr(
        docs, "documents", lambda _: {tmp_path / "a.md": "# A\n## Detail\n<script>no</script>\n"}
    )
    first = docs.build(tmp_path)
    assert first == docs.build(tmp_path)
    assert b"a.md.html#detail" in first["index.html"] and b"<script>" not in first["a.md.html"]
    (tmp_path / "CITATION.cff").write_text(
        (ROOT / "CITATION.cff").read_text().replace(docs.__version__, "99.0.0")
    )
    with pytest.raises(StageError):
        docs.versions(tmp_path)
