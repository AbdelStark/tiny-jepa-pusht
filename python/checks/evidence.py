"""Review every declared candidate record, including partially populated research trees."""

from pathlib import Path

from checks.candidate import CARD, DECISION, retain
from jepa_pusht.distribution import cleared
from jepa_pusht.gate import verified_evidence
from jepa_pusht.provenance import read_json, resolve_output, resolve_root
from jepa_pusht.records import MODEL, exact, require
from jepa_pusht.registry import GRAPH, REGISTRY, label_marker, read_registry
from jepa_pusht.report import SVG, render
from jepa_pusht.results import GATE, SELECTIONS, freeze_commit, read_result


def check(root: Path) -> str:
    bundle = resolve_output(root, "web/bundle.json")
    released = bundle.exists() and read_json(bundle).get("status") == "released"
    approved = cleared(root)
    reported = any(resolve_output(root, name).exists() for name in (SVG, CARD, DECISION))
    require(not released or approved, "rights", "E_GATE")
    staged = {
        path.relative_to(root).as_posix()
        for path in (root / "results").rglob("*")
        if path.is_file() or path.is_symlink()
    }
    if not (root / REGISTRY).exists():
        require(
            not staged
            and not released
            and not reported
            and not any((root / name).exists() for name in (GRAPH, GATE)),
            "partial",
            "E_GATE",
        )
        return "No research candidate. Only the offline fixture checks apply."
    registry = read_registry(root)
    label = label_marker(registry["training"])["path"].split("/")[3]
    inventory = set()

    def receipts(key, *extra):
        inventory.update(
            f"results/runs/{key}/{name}" for name in ("manifest.json", "settings.json", *extra)
        )

    receipts(label, "split.json", *(f"shard-{i:03d}.json" for i in range(36)))
    receipts(registry["training"]["run_id"], "metrics.jsonl")
    receipts(registry["export"]["run_id"])
    freeze = freeze_commit(root) if (root / GATE).exists() else None
    seen = 0
    for group, system in SELECTIONS:
        path = f"results/{group}/{system}.json"
        if path not in staged:
            continue
        row = read_result(root, group, system, freeze=None if group == "dev" else freeze)
        receipts(row["manifest"]["run_id"], "split.json")
        inventory.update([path, f"results/{group}/tasks.json", f"results/{group}/demos.json"])
        seen += 1
    exact(sorted(staged), sorted(inventory), "evidence_files")
    if seen == len(SELECTIONS) or released or reported:
        decision, _ = verified_evidence(root, promote=released)
        if released or reported:
            render(root, check=True)
        if released or (root / CARD).exists() or (root / DECISION).exists():
            retain(root, check=True)
        return f"Full measurement set for {MODEL}. Scientific gate passed = {decision['passed']}."
    return f"Validated candidate {MODEL} with {seen} of {len(SELECTIONS)} measurements. Promotion pending."


if __name__ == "__main__":
    print(check(resolve_root(Path.cwd())))
