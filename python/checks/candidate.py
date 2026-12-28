"""Freeze development evidence, or retain the measured decision and a model card."""

import sys
from pathlib import Path

from jepa_pusht.gate import compare, verified_evidence
from jepa_pusht.provenance import (
    encode,
    git_state,
    resolve_output,
    resolve_root,
    write_bytes,
    write_json,
)
from jepa_pusht.records import MODEL, exact, require
from jepa_pusht.registry import read_registry
from jepa_pusht.results import GATE, freeze_commit, gate_policy, read_result

CARD = f"models/{MODEL}.md"
DECISION = "docs/results/decision.json"


def freeze(root):
    require(not git_state(root)[1], "dirty", "E_GATE")
    path = resolve_output(root, GATE)
    require(
        not path.exists()
        and not any((root / "results" / g).exists() for g in ("official", "test")),
        "freeze",
        "E_GATE",
    )
    entry = read_registry(root)
    row = read_result(root, "dev", MODEL, freeze=None)
    exact(row["model_sha256"], entry["file"]["sha256"], "model")
    write_json(path, gate_policy(entry["file"]["sha256"]), replace=False)
    print("Commit models/gate.json before evaluating the locked task sets.")


def retain(root, *, check):
    decision, rows = verified_evidence(root, promote=False)
    registry = read_registry(root)
    status = "passed" if decision["passed"] else "failed"
    test = rows["test", MODEL]
    counts = compare(rows)["test", "no-op"]
    examples = [
        f"row {i}, episode {test.pairs[i][0]}, start {test.pairs[i][1]}"
        for i, flag in enumerate(test["outcomes"])
        if flag == "0"
    ][:3]
    lo, hi = test["wilson_95"]
    card = f"""# Push-T controller {MODEL}

The [scientific gate](../{DECISION}) **{status}**. This record describes
the frozen experiment. Consult the [distribution inventory](../docs/distribution.json)
for licence and review decisions. The project code licence alone grants no
permission to redistribute the model or the replay states.

## Intended use

Plan 25 two-axis actions from two 64 × 64 RGB frames in simulated Push-T.
The model uses a 96-dimensional latent, residual action-conditioned dynamics,
an initial proposal and 30 rounds of 300 candidates with 30 elites. The
[graph](./{MODEL}.jepa) occupies 182,384 bytes. Its full SHA-256 is
`{decision["model_sha256"]}`. The planner and host runtime ship separately.
Do not connect this research model to physical actuators.

## Training and freeze

The [recipe](../python/configs/{MODEL}.toml) fits a student on 36 shards.
Only training demonstrations supply the action scaler, projection and
calibration. The CPU run uses 16,000 float updates, followed by 1,500
quantization-aware updates. The [registry](./{MODEL}.json) records
the projection, checkpoint, validation metrics and export scales.

- Training run `{registry["training"]["run_id"]}`
- Export run `{registry["export"]["run_id"]}`
- [Frozen policy](./gate.json) at `{freeze_commit(root)}`

## Measurements and limitations

The [test record](../results/test/{MODEL}.json) has {test["successes"]}/500
successes with Wilson 95% endpoints {lo:.6f} and {hi:.6f}. The
[zero-action policy](../results/test/no-op.json) has {rows["test", "no-op"]["successes"]}/500.
Only the student solved {counts["only_a"]} tasks and only the control solved
{counts["only_b"]}. The threshold uses unrounded values.

The first failures in [test order](../results/test/tasks.json) use zero-based
indices. Examples include {" and ".join(examples) if examples else "no observed failures"}.
A failure means the controller missed the goal within the 50-step budget.
The outcome bits cannot identify the cause of a miss.

The [full comparison](../README.md#measurements) separates development,
official and held-out tasks. Official tasks overlap training demonstrations
in 44 of 50 cases. Test tasks share 19 demonstrations and the browser exposes
50 states from that selection. Images come from rerendered states. The
teacher comparison uses the same local evaluation protocol. Neither a
published teacher score nor browser physics defines these measurements.
"""
    for name, content in ((DECISION, encode(decision)), (CARD, card.encode())):
        dest = resolve_output(root, name)
        if check:
            require(dest.is_file() and dest.read_bytes() == content, name, "E_GATE")
        else:
            write_bytes(dest, content)


if __name__ == "__main__":
    root = resolve_root(Path.cwd())
    if sys.argv[1:] == ["freeze"]:
        freeze(root)
    elif sys.argv[1:] == ["retain"]:
        retain(root, check=False)
    else:
        raise SystemExit("Expected freeze or retain")
