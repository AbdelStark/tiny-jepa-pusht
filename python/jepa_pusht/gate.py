"""Recompute the six promotion predicates from a local checkout, without mutation."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypedDict

from jepa_pusht.errors import StageError, fail
from jepa_pusht.format import load
from jepa_pusht.metrics import Comparison, ResultRecord, bits, paired, wilson_interval
from jepa_pusht.pipeline import Stage, progress
from jepa_pusht.provenance import (
    Ref,
    describe_host,
    fields,
    read_json,
    ref,
    resolve_output,
    sha256_bytes,
    validate_manifest,
)
from jepa_pusht.records import MODEL, exact, require, run_settings
from jepa_pusht.registry import GRAPH, REGISTRY, published, read_registry
from jepa_pusht.results import (
    GATE,
    KEYS,
    SELECTIONS,
    freeze_commit,
    gate_policy,
    read_result,
    read_selection,
    summary_check,
)
from jepa_pusht.spec import TASK_COUNTS

CHECKS = ("identity", "bytes", "protocol", "coverage", "statistics", "usefulness")
EXPECTED_BYTES = {
    "total": 182384,
    "header": 128,
    "directory": 2688,
    "weights": 172976,
    "biases": 3272,
    "requantization": 3320,
}
Rows = dict[tuple[str, str], ResultRecord]


class Check(TypedDict):
    id: str
    passed: bool
    observed: str


class Decision(TypedDict):
    schema: int
    kind: str
    passed: bool
    model_sha256: str | None
    checks: list[Check]


def _artifact(root: Path, group: str, system: str) -> Path:
    path = resolve_output(root, f"results/{group}/{system}.json")
    if not path.is_file():
        fail("E_GATE", f"{group}.{system}")
    return path


def evidence_refs(root: Path) -> list[Ref]:
    names = [GRAPH, REGISTRY, GATE] + [
        f"results/{group}/{system}.json" for group, system in SELECTIONS
    ]
    names.extend(
        f"results/{group}/{name}.json" for group in TASK_COUNTS for name in ("tasks", "demos")
    )
    refs = []
    for name in names:
        path = resolve_output(root, name)
        if path.is_file() and path.stat().st_size <= 8 << 20:
            refs.append(ref(path, name))
    return refs


def compare(rows: Rows) -> dict[tuple[str, str], Comparison]:
    return {
        (group, system): paired(rows[group, MODEL], rows[group, system])
        for group, system in SELECTIONS
        if system != MODEL
    }


def usefulness(student: ResultRecord, control: ResultRecord) -> tuple[bool, str]:
    paired(student, control)
    exact(student["n"], 500, "test_count")
    won = int(bits(student["outcomes"], 500).sum())
    base = int(bits(control["outcomes"], 500).sum())
    low, _ = wilson_interval(won, 500)
    return (
        low >= 0.04 and won > base,
        f"student {won} of 500, no-op {base} of 500, lower {low:.12g}",
    )


@dataclass
class Evidence:
    root: Path
    rows: Rows = field(default_factory=dict)
    model_sha256: str | None = None

    def identity(self) -> str:
        graph = load(resolve_output(self.root, GRAPH))
        self.model_sha256 = sha256_bytes(graph.raw)
        exact(read_json(resolve_output(self.root, GATE)), gate_policy(self.model_sha256), "gate")
        read_registry(self.root)
        freeze_commit(self.root)
        return self.model_sha256

    def size(self) -> str:
        counts = load(resolve_output(self.root, GRAPH)).byte_accounting()
        exact(counts, EXPECTED_BYTES, "size")
        registry = read_json(resolve_output(self.root, REGISTRY))
        exact(registry.get("bytes"), counts, "accounting")
        exact(
            read_json(resolve_output(self.root, GATE)).get("max_bytes"),
            counts["total"],
            "max_bytes",
        )
        return f"{counts['total']} bytes"

    def protocol(self) -> str:
        freeze = freeze_commit(self.root)
        stacks = []
        native = []
        for group, system in SELECTIONS:
            _artifact(self.root, group, system)
            row = read_result(
                self.root,
                group,
                system,
                freeze=None if group == "dev" else freeze,
                statistics=False,
            )
            stacks.append(row["manifest"]["packages"])
            if system == MODEL:
                native.append(row["runtime_sha256"])
            self.rows[group, system] = row
        exact(stacks, [stacks[0]] * len(stacks), "packages")
        exact(native, [native[0]] * 3, "runtime")
        return f"verified runtime {native[0]}"

    def coverage(self) -> str:
        freeze = freeze_commit(self.root)
        for group, system in SELECTIONS:
            row = fields(read_json(_artifact(self.root, group, system)), KEYS, kind="result")
            exact(
                [row["system"], row["tasks"], row["n"]],
                [system, group, TASK_COUNTS[group]],
                "coverage",
            )
            bits(row["outcomes"], row["n"])
            run = validate_manifest(row["manifest"])
            values = run_settings(published(self.root, run, "settings.json"), run)
            exact(
                [values.get("freeze"), values.get("label")],
                [None if group == "dev" else freeze, None],
                "freeze",
            )
        return f"six results, freeze {freeze}"

    def statistics(self) -> str:
        for group, system in SELECTIONS:
            pairs, ids, _ = read_selection(self.root, group)
            row = ResultRecord(
                fields(read_json(_artifact(self.root, group, system)), KEYS, kind="result"), pairs
            )
            summary_check(row, ids)
            if (group, system) in self.rows:
                exact(row, self.rows[group, system], "changed_result")
            self.rows[group, system] = row
        test = compare(self.rows)["test", "no-op"]
        return f"only student {test['only_a']}, only no-op {test['only_b']}, exact {test['p_exact']:.12g}"

    def decide(self) -> Decision:
        checks = []
        for i, check in enumerate(CHECKS, 1):
            try:
                if check == "usefulness":
                    require(("test", MODEL) in self.rows and ("test", "no-op") in self.rows, "test")
                    passed, observed = usefulness(
                        self.rows["test", MODEL], self.rows["test", "no-op"]
                    )
                else:
                    method = (
                        self.identity,
                        self.size,
                        self.protocol,
                        self.coverage,
                        self.statistics,
                    )[i - 1]
                    observed = method()
                    passed = True
            except StageError as exc:
                passed, observed = False, f"{exc.code} {exc.field or check}"
            except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError):
                passed, observed = False, f"E_SCHEMA {check}"
            checks.append(Check(id=check, passed=passed, observed=observed))
            progress("check", i, len(CHECKS), f"{check} {'pass' if passed else 'fail'} {observed}")
        return Decision(
            schema=1,
            kind="decision",
            passed=all(c["passed"] for c in checks),
            model_sha256=self.model_sha256,
            checks=checks,
        )


def check_gate(root: Path) -> Decision:
    return Evidence(root).decide()


def verified_evidence(root: Path, *, promote: bool) -> tuple[Decision, Rows]:
    evidence = Evidence(root)
    decision = evidence.decide()
    for item in decision["checks"]:
        if not item["passed"] and (promote or item["id"] != "usefulness"):
            fail("E_GATE", item["id"])
    return decision, evidence.rows


def run_stage(args: argparse.Namespace, stage: Stage) -> list[Ref]:
    stage.begin(
        {"checks": list(CHECKS)},
        evidence_refs(stage.root),
        describe_host("integer", 1, 1),
        readonly=True,
    )
    verified_evidence(stage.root, promote=True)
    return []
