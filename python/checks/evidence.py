"""Review every declared candidate record, including partially populated research trees."""

from pathlib import Path

from checks.candidate import CARD, DECISION, retain
from jepa_pusht import motion
from jepa_pusht.distribution import cleared
from jepa_pusht.gate import verified_evidence
from jepa_pusht.provenance import read_json, resolve_output, resolve_root, validate_manifest
from jepa_pusht.records import MODEL, exact, lookup, require
from jepa_pusht.registry import CONFIG, GRAPH, REGISTRY, check_training, label_marker, read_registry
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
    registry = read_registry(root) if resolve_output(root, REGISTRY).exists() else None
    inventory = set()
    if any(
        resolve_output(root, name).exists()
        for name in (
            motion.GRAPH,
            motion.REGISTRY,
            motion.GATE,
            motion.BENCHMARK,
            motion.SUMMARY,
            motion.CARD,
        )
    ):
        motion.verify(root)
        inventory.add(motion.BENCHMARK)

    def receipts(key, *extra):
        inventory.update(
            f"results/runs/{key}/{name}" for name in ("manifest.json", "settings.json", *extra)
        )

    # Full training records can precede permission to distribute a graph.
    for path in sorted((root / "results/runs").glob("*/metrics.jsonl")):
        key = path.parent.name
        if registry and registry["training"]["run_id"] == key:
            training = registry["training"]
        else:
            marker = resolve_output(root, f"results/runs/{key}/manifest.json")
            training = validate_manifest(read_json(marker))
            exact(training["run_id"], key, "training_id")
            parents = training["inputs"]
            archives = [lookup(parents, f"work/labels/shard-{i:03d}.npz") for i in range(36)]
            check_training(root, training, archives, lookup(parents, CONFIG))
        label = label_marker(training)["path"].split("/")[3]
        receipts(label, "split.json", *(f"shard-{i:03d}.json" for i in range(36)))
        receipts(key, "metrics.jsonl")

    if registry is None:
        require(
            staged == inventory
            and not released
            and not reported
            and not any(resolve_output(root, name).exists() for name in (GRAPH, GATE)),
            "partial",
            "E_GATE",
        )
        if inventory:
            return "Verified training and label receipts. No registered graph or evaluation."
        return "No research candidate. Only the offline fixture checks apply."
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
        result = f"Full measurement set for {MODEL}. Scientific gate passed = {decision['passed']}."
        if motion.BENCHMARK in inventory:
            result += " Verified the paired motion study, 950 continuations and 190 stress tasks."
        return result
    return f"Validated candidate {MODEL} with {seen} of {len(SELECTIONS)} measurements. Promotion pending."


if __name__ == "__main__":
    print(check(resolve_root(Path.cwd())))
