# RFC-0011: Model promotion and measured reports

- Status: Accepted
- Authors: @AbdelStark
- Created: 2026-12-28
- Target milestone: v1.0

## Summary

Freeze one candidate and a written gate policy before viewing test outcomes.
Bind results to the complete file, ordered tasks and policy, recompute metrics
offline, and derive all release tables and demo claims from that decision.

## Motivation

The [baseline](../spec/11-baseline.md#starting-point) contains a plausible
model file without a registry, measurements or reporting implementation.
A correct hash on a placeholder is not evidence that the controller works.
The release must survive a reviewer recomputing counts from the raw rows.

## Goals

- Give a trained model a verifiable lineage through export and evaluation.
- Block missing, stale, malformed, diagnostic or failing evidence.
- Regenerate public measured claims without training or network access.

## Non-Goals

- No leaderboard, new sweep, model selection on test tasks or assertion that a particular success rate will be reached.

## Proposed Design

### Registry

`models/z96_int8.json` identifies `models/z96_int8.jepa`. Use the
[scale record](RFC-0004-integer-export.md#scale-record) and
[run manifests](../spec/03-data-model.md#lineage).

```text
Registry = {schema:1,kind:"model",name:"z96_int8",file:Ref,
  bytes:ByteCounts,bits:8,student:Student,cem:CemConfig,scaler:"train",
  config:Ref,projection:Ref,checkpoint:Ref,labels:Ref[36],
  scales:ScaleRecord,training:Manifest,export:Manifest,dev:Validation}
Gate = {schema:1,kind:"gate",model:"z96_int8",tasks:"test",
  max_bytes:182384,min_n:500,min_wilson_low:0.04,require_no_op_win:true,
  protocol:"pusht-rendered-v1",pairs_sha256:Hash,candidate_sha256:Hash}
Decision = {schema:1,kind:"decision",passed:bool,model_sha256:Hash,
            checks:{id:string,passed:bool,observed:string}[]}
```

Use verified archive references and retain small receipt copies for
all label shards. Verify training and export source identities, data pins,
36-shard prefix, input/output links, completed float and QAT phases,
calibration, dev validation and whole-file accounting. A missing work
file after publication is permitted only with a recorded digest, length,
verified parent receipt and pinned regeneration path. The file, registry,
task and demo manifests, results and settings must be available offline.

### Measurement order

1. From clean source provision locked dependencies and run `make native data`,
   `make labels SHARDS=36`, `make train MODEL=z96_int8 SHARDS=36` and
   `make export MODEL=z96_int8` sequentially. Register the training and
   export inputs. Use isolated clean worktrees for measurements so
   uncommitted outputs cannot masquerade as clean source.
2. Run `make eval MODEL=z96_int8 TASKS=dev` on 200 tasks and verify
   parity, scales and finite diagnostics. Freeze the reviewed model,
   registry, settings and `models/gate.json` by commit before test access.
   Record the freeze commit in every subsequent result's input settings.
   No solver tuning in the release run.
3. On that same frozen candidate run `make eval MODEL=teacher TASKS=official`,
   `make eval MODEL=no-op TASKS=official` and
   `make eval MODEL=z96_int8 TASKS=official` on 50 ordered pairs each.
   Run `make eval MODEL=no-op TASKS=test` and
   `make eval MODEL=z96_int8 TASKS=test` on 500 each. Copy validated
   results and tasks to their canonical paths. Preserve negative results.
4. Run `make gate`, `make report`, `make demo MODEL=z96_int8`, `make wasm`
   and refresh the bundle receipt for those exact module bytes. Regenerate
   reference fixtures explicitly. Run `make parity e2e`, `make bench`
   and [release verification](RFC-0012-delivery.md#distribution).
   The gate validates scientific evidence before the bundle exists.
   Release verification additionally checks the actual bundle and rights.

### Promotion

`check_gate(root:Path) -> Decision` runs read-only. Check all independent
predicates. A missing dependency fails affected checks. Never default an absent
measurement to zero. Emit stable check IDs and use `E_GATE` for any failure.

| ID | Predicate |
| --- | --- |
| `identity` | Parse and hash the graph, match the frozen candidate and registry, verify parent records, no dirty producer, smoke flag clear, exact recipe and scales. |
| `bytes` | Recompute all six fields. Enforce the v1 shape and `total=182384≤max_bytes`. |
| `protocol` | Require [task hashes](../spec/11-baseline.md#input-fingerprints), ordered demo IDs and counts, goal offset, seed 42, student `(300,30,30,8192,1)` and five executed blocks. Require the exact control settings and runtime identity across corresponding student results. |
| `coverage` | Require the six result records including dev, exact system names, canonical paths, counts and [protocol](RFC-0008-evaluation.md#result-record). Require committed freeze and matching identities for scored results. |
| `statistics` | Recompute per-demo counts, outcome totals, rates, paired discordances and intervals. Reject a difference over 1e−12 for fractions or any difference in counts. |
| `usefulness` | On test, unrounded student Wilson lower endpoint ≥ 0.04 and student successes strictly exceed paired no-op successes. Use the [predeclared floor](../spec/11-baseline.md#control-floor). |

Validate the policy constants themselves. A local threshold change cannot
waive a failure. A failed gate leaves the prior release intact. Publish
failed research evidence only with its failure and no promotion. Changing
the recipe after viewing test results requires a new protocol, explicit
exposure disclosure and review before any new claim.

### Reports

`report.update_readme(*,check:bool) -> None` validates source records
with the same readers. Generate only the block between exactly one pair
of `<!-- measurements:start -->` and `<!-- measurements:end -->` markers
and `docs/results/size-success.svg`. Refuse missing or duplicate markers.
Sort by set (dev, official, test) and system (no-op, teacher, student).
Include protocol, k/n, percentage and Wilson endpoints to one decimal
percent, demo count, file and runtime sizes, paired counts, timing unit,
digest links and status. Retain full precision on disk. Use decimal
half-even display rounding. Keep published references separately sourced
or omit them. Show failures and limitations in the model card, including
the public test subset and differences from upstream rendering. No bar
for missing data. Label the axes with file bytes and success fraction
and provide the table as a text alternative.

Use a headless fixed-size figure, embedded paths, fixed SVG ID salt
and no timestamp. `--check` renders in memory and fails on stale bytes
without touching the tree. Before candidate evidence exists, verify a
separate miniature fixture via CI. Never present fixture rows as research
results. A partial real evidence tree must produce a specific missing-record
diagnostic. It cannot satisfy release verification.

## Alternatives Considered

- A single reported best run is easy to read. It conceals selection and cannot validate the denominator.
- A copied paper target seems convenient. The observation path and task exposure differ, so use a fixed local control criterion and report teacher measurements separately.
- Hand-maintained tables avoid a renderer dependency but drift independently of hash and outcome records.

## Drawbacks

Qualification costs several runs. A modest control floor cannot establish
high reliability. Correlated tasks limit interpretation. A new measured
candidate requires fresh records even for a metadata-only byte change.

## Migration / Rollout

Add fixture-backed validation and report tests first. Register a real
candidate separately, freeze it, then collect evidence and promote only
after review. Keep `make gate` strict throughout.

## Testing Strategy

- Starting from a complete fixture, independently alter model bytes, recipe, receipt, task order, outcome, interval, smoke flag, CEM, freeze ID, threshold or source cleanliness. Check the responsible ID.
- Verify 28/500 fails and 29/500 clears only the interval condition. An equal no-op count must still fail.
- Run the report twice and compare bytes. Corrupt each generated file, remove one marker, hide one result and check nonzero status with an unchanged tree under `--check`.

## Open Questions

None. Actual performance is an experimental result with a fixed pass rule.

## References

- [Runbook at the starting revision](../REPRODUCE.md)
- [Release criteria](../spec/00-overview.md#release-criteria)
- [Bundle](RFC-0010-browser-demo.md#bundle)
