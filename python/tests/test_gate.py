"""Both fixture pass and failure cases exercise the production verifier."""

import json
import shutil
from contextlib import contextmanager
from dataclasses import replace

import pytest

from jepa_pusht import cli, report
from jepa_pusht.errors import StageError
from jepa_pusht.format import FLAG_SMOKE, load, serialize
from jepa_pusht.gate import CHECKS, check_gate
from jepa_pusht.provenance import read_json, write_json
from jepa_pusht.records import MODEL
from jepa_pusht.registry import GRAPH, REGISTRY
from tests.evidence import build, outcomes


@pytest.fixture(scope="module")
def corpus(tmp_path_factory, simulated_data):
    with pytest.MonkeyPatch.context() as mp:
        yield build(tmp_path_factory.mktemp("synthetic"), mp, simulated_data)


@contextmanager
def mutate(path):
    raw = path.read_bytes()
    try:
        yield path
    finally:
        path.write_bytes(raw)


def failed(root, expected):
    decision = check_gate(root)
    assert not decision["passed"]
    assert {item["id"] for item in decision["checks"] if not item["passed"]} >= set(expected)


def test_training_only_tree(corpus, tmp_path, monkeypatch):
    from checks import evidence

    monkeypatch.setattr(evidence, "cleared", lambda root: False)
    tree = tmp_path / "clone"
    shutil.copytree(
        corpus, tree, ignore=shutil.ignore_patterns("work", "models", "results", "docs")
    )
    runs = corpus / "results/runs"
    for pattern in ("*/metrics.jsonl", "*/shard-000.json"):
        folder = next(runs.glob(pattern)).parent
        shutil.copytree(folder, tree / "results/runs" / folder.name)
    assert evidence.check(tree).startswith("Verified training and label receipts")
    failed(tree, ["identity", "coverage"])
    for filename in ("metrics.jsonl", "shard-011.json", "split.json"):
        with mutate(next((tree / "results/runs").glob("*/" + filename))) as record:
            record.unlink()
            with pytest.raises(StageError):
                evidence.check(tree)
    write_json(tree / "results/dev/tasks.json", {"schema": 1, "kind": "tasks"})
    with pytest.raises(StageError):
        evidence.check(tree)


def test_empty(tmp_path):
    result = check_gate(tmp_path)
    assert not result["passed"] and result["model_sha256"] is None
    assert [c["id"] for c in result["checks"]] == list(CHECKS)
    assert not list(tmp_path.iterdir())


def test_complete_gate(corpus, capfd, monkeypatch):
    result = check_gate(corpus)
    assert result["passed"], str(result["checks"])
    monkeypatch.chdir(corpus)
    assert cli.main(["gate"]) == 0
    out, err = capfd.readouterr()
    assert json.loads(out)["outputs"] == []
    assert [json.loads(line)["index"] for line in err.splitlines()][1:-1] == list(range(1, 7))
    with mutate(corpus / "results/official/teacher.json") as path:
        path.unlink()
        assert cli.main(["gate"]) == 1
        out, err = capfd.readouterr()
        assert not out and "official.teacher" in err and "E_GATE" in err


def test_threshold_and_control(corpus):
    dest = corpus / "results/test"
    ids = read_json(dest / "demos.json")["ids"]
    for system, count in ((MODEL, 28), ("no-op", 29)):
        with mutate(dest / f"{system}.json") as path:
            write_json(path, outcomes(read_json(path), ids, count))
            failed(corpus, ["usefulness"])
            report.render(corpus, check=False)
            assert "gate **failed**" in (corpus / "README.md").read_text()


@pytest.mark.parametrize(
    "file,keys,value,predicate",
    [
        ("models/gate.json", ("min_wilson_low",), 0.01, "identity"),
        (REGISTRY, ("bytes", "total"), 16384, "bytes"),
        (REGISTRY, ("training", "dirty"), True, "identity"),
        (REGISTRY, ("scales", "noise_seed"), 3, "identity"),
        (REGISTRY, ("scales", "mean"), [0.0, 0.0], "identity"),
        (REGISTRY, ("labels", 0, "sha256"), "b" * 64, "identity"),
        ("results/official/teacher.json", ("model_sha256",), "b" * 64, "protocol"),
        ("results/official/no-op.json", ("success_rate",), 6.0, "statistics"),
        ("results/official/no-op.json", ("wilson_95", 0), 0.0, "statistics"),
        ("results/test/no-op.json", ("outcomes",), "0" * 499, "coverage"),
        ("results/test/z96_int8.json", ("by_demo", 0, "n"), 7, "statistics"),
        ("results/test/z96_int8.json", ("policy", "cem", "iters"), 1, "protocol"),
        ("results/test/z96_int8.json", ("runtime_sha256",), "7" * 64, "protocol"),
        ("results/test/tasks.json", ("pairs", 0), [6, 0], "protocol"),
        ("results/test/demos.json", ("ids", 0), 4, "statistics"),
    ],
)
def test_reject_edits(corpus, file, keys, value, predicate):
    with mutate(corpus / file) as path:
        obj = read_json(path)
        parent = obj
        for key in keys[:-1]:
            parent = parent[key]
        parent[keys[-1]] = value
        write_json(path, obj)
        failed(corpus, [predicate])


def test_freeze_and_producers(corpus):
    row = read_json(corpus / "results/test/no-op.json")
    run = row["manifest"]["run_id"]
    settings = corpus / "results/runs" / run / "settings.json"
    with mutate(settings):
        obj = read_json(settings)
        obj["values"]["freeze"] = "0" * 40
        write_json(settings, obj)
        failed(corpus, ["protocol", "coverage"])
    with mutate(corpus / GRAPH) as graph:
        file = load(graph)
        graph.write_bytes(
            serialize(replace(file.header, flags=file.header.flags | FLAG_SMOKE), file.tensors)
        )
        failed(corpus, ["identity"])
    with mutate(next((corpus / "results/runs").glob("*/shard-004.json"))) as receipt:
        receipt.unlink()
        failed(corpus, ["identity"])


def test_repeatable_report(corpus, monkeypatch, capfd):
    from matplotlib import rc_context

    monkeypatch.chdir(corpus)
    report.update_readme(check=False)
    readme, svg = corpus / "README.md", corpus / report.SVG
    first = [x.read_bytes() for x in (readme, svg)]
    assert b"29/500" in first[0] and b"5.8%" in first[0] and b"per batch" in first[0]
    assert b"% to " in first[0] and b"| N/A | N/A | N/A |" in first[0]
    assert b"dc:date" not in first[1] and b"<path" in first[1]
    assert all(line == line.rstrip() for line in first[1].splitlines())
    with rc_context({"axes.facecolor": "red", "figure.facecolor": "blue"}):
        report.update_readme(check=False)
    assert first == [x.read_bytes() for x in (readme, svg)]
    assert cli.main(["report", "--check"]) == 0
    out, _ = capfd.readouterr()
    assert len(json.loads(out)["outputs"]) == 2
    for modified in (readme, svg):
        with mutate(modified):
            modified.write_bytes(
                modified.read_bytes().replace(b"5.8%", b"6.7%") if modified == readme else b"x"
            )
            before = modified.read_bytes()
            with pytest.raises(StageError, match="E_GATE"):
                report.update_readme(check=True)
            assert modified.read_bytes() == before
    with mutate(readme):
        for marker in ("", report.START * 2):
            readme.write_text(marker + report.END)
            with pytest.raises(StageError, match="markers"):
                report.update_readme(check=True)
    with mutate(corpus / "results/test/no-op.json") as path:
        path.unlink()
        with pytest.raises(StageError, match="E_GATE"):
            report.update_readme(check=True)
    assert first == [x.read_bytes() for x in (readme, svg)]


def test_retained_card_and_decision(corpus):
    from checks.candidate import CARD, DECISION, freeze, retain

    with pytest.raises(StageError):
        freeze(corpus)
    retain(corpus, check=False)
    retain(corpus, check=True)
    assert "29/500" in (corpus / CARD).read_text()
    assert read_json(corpus / DECISION) == check_gate(corpus)
    with mutate(corpus / CARD) as card:
        card.write_text("stale")
        with pytest.raises(StageError):
            retain(corpus, check=True)


def test_lockstep_version_rollover_preserves_only_the_local_package(corpus, monkeypatch):
    from jepa_pusht import registry

    original = registry.__version__
    monkeypatch.setattr(registry, "__version__", "1.0.0")
    with mutate(corpus / "python/uv.lock") as py, mutate(corpus / "rust/Cargo.lock") as rs:
        for path, name in ((py, "jepa-pusht"), (rs, "jepa_pusht")):
            prefix = f'name = "{name}"\nversion = "'
            path.write_text(path.read_text().replace(prefix + original + '"', prefix + '1.0.0"'))
        registry.read_registry(corpus)
        py.write_bytes(py.read_bytes() + b"\n")
        with pytest.raises(StageError):
            registry.read_registry(corpus)
