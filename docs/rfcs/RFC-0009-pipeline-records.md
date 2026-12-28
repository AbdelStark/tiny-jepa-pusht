# RFC-0009: Stage records, diagnostics and recovery

- Status: Accepted
- Authors: @AbdelStark
- Created: 2026-12-28
- Target milestone: v0.4

## Summary

Treat a completed stage as a manifest and immutable outputs bound to
content-addressed parents. Route user input through one CLI validation
boundary. Publish a manifest last and give every event a stable run ID.

## Motivation

The [pipeline isolation rules](../spec/01-architecture.md#isolation-rules)
must survive a failed export and a second invocation using the same name.
Appending a new run to old training metrics or replacing only a model file
can make a good score refer to the wrong experiment.

## Goals

- Reconstruct an operation from its resolved settings, versions and parent records.
- Keep prior completed runs intact after failed writes and reject mixed generations.
- Keep progress machine-readable, bounded and free of private paths.

## Non-Goals

- No remote scheduler, database, distributed locks or automatic restart of optimiser state.

## Proposed Design

### Entry points

`main(argv: list[str] | None = None) -> int` parses the
[command grammar](../spec/02-public-api.md#commands). The module entry
point exits with that value. A gate returns a decision internally and maps
its checks to progress events and the common command envelope. Stage functions accept validated settings and
return output references, never process exits. `resolve_root(cwd:Path) -> Path`
and `resolve_output(root:Path,relative:str) -> Path` enforce root containment,
reject output aliases and avoid deriving paths from installation prefixes.
Validate configuration and stage-specific constraints before opening a run.
Use lazy imports so help, format and integer operations do not initialise
training. Restrict command stages to local inputs after acquisition.

### Identity

`manifest(stage:Stage, settings:Ref, inputs:list[Ref], host:Host) -> Manifest`
follows the [lineage schema](../spec/03-data-model.md#lineage). Capture full
source commit, dirty state before writing, package versions from installed
metadata, all three lock references, applicable native or module digest,
OS and CPU description without host identifier, precision, seeds, actual
threads and workers. A failed revision or version probe is an error for
canonical runs. Diagnostic runs without a clean source stay in work storage
and cannot be promoted. Settings files use
`{schema:1,kind:"settings",stage:Stage,values:object}` whose required values
are all resolved arguments for the stage, the relevant RFC recipe, ordered
input selection and runtime switches. Exclude target location, timestamps
and secrets. Use portable logical paths for path arguments.

```text
identity = {stage,commit,dirty,package,python,packages,host,locks,settings,inputs}
run_id   = H(identity)
receipt  = identity + {schema:1,kind:"run",run_id,created,outputs}
```

Sort unordered references by logical path. Preserve ordered lists within
settings. Never include a manifest's own hash in its identity. Hash settings
as actual file bytes. Record exact integer seed strings where required.
Two floating retrains may share an intended identity. Distinguish their
actual outputs by digest and forbid overwriting the first completed run.

### Commit protocol

`write_json(path:Path,value:Record) -> Ref` checks schema, serialises
once, writes an exclusive temporary sibling, flushes, syncs, then atomically
renames. Apply the same rule to binary outputs. Sync directories where
supported. Use one exclusive local writer lock per destination. A competing
writer fails with `E_BUSY`. Never automatically steal a lock. A maintainer
may clear a stale lock after confirming no live writer and verifying the
previous receipt. Keep uncommitted files invisible to readers.

- Stage private work under `work/stages/STAGE/RUN_ID/`. Store resolved
  settings and a manifest there. Publish train outputs at `work/runs/NAME/`
  via a complete directory rename. The training directory includes a
  manifest copy. Shards use their [own commit points](RFC-0002-teacher-labels.md#shard-commit).
- Stage public model and evidence additions in a fresh checkout or temporary
  tree. Publish the model bytes then registry, or task files then result.
  The registry or result is the commit marker. Refuse conflicting completed
  records. Reuse an existing record only after full hash and parent checks.
  For several tracked web files, stage the entire directory separately,
  validate, preserve the prior bundle, then publish the bundle receipt last.
  A consumer must reject mixed hashes. An interrupted replacement restores
  the saved directory before the next attempt.
- Canonical records retain their settings in `results/runs/RUN_ID/settings.json`
  and parent evidence references. A result or registry containing its own
  manifest lists only external outputs, never itself. Copy small necessary
  parent records to `results/runs/`. Store large private refs with the
  `work/` prefix and a pinned regeneration recipe. Verification of a release
  checks those recorded identities without requiring private data.
- Route labelled trials to `work/diagnostics/SET/SYSTEM-LABEL.json`.
  Read-only `gate` and `report --check` derive an ID from validated inputs
  in memory and leave no locks or generated files in the tree. Local checks
  may run on a dirty worktree. Only reviewed clean producer inputs qualify
  as release evidence.

### Diagnostics

Translate boundary exceptions into [stable codes](../spec/04-error-model.md#failure-catalogue).
The outer command maps them to exit status. `emit(event:Event) -> None`
writes one redacted JSON line to stderr using a parent-assigned sequence.
Worker results carry index and duration. Emit them in input order. Use the
[metric schema](../spec/05-observability.md#streams) for training and emit
no more than one progress event per completed work unit. On SIGINT stop
dispatch, drain or cancel pending work, close pools and invalidate incomplete
outputs. Retry only transient acquisition failures.

## Alternatives Considered

- Hashing a config alone would make lookup cheap but conflate changed inputs and libraries.
- A transactional service could coordinate multiple hosts. All required stages run on one workstation and can use local atomic writes.
- Plain-text progress is compact for humans. A typed stderr stream lets CI distinguish an incomplete run from a zero score.

## Drawbacks

Hash verification adds I/O. Strict identity forces some unnecessary
recomputation. Two-file publication needs receipt-aware readers. Recovery
from a killed writer sometimes requires manual stale-lock cleanup.

## Migration / Rollout

Retain public stage names. Introduce schema readers and CLI boundaries
before emitting new records. Give old unversioned results read-only
historical status. Rebuild missing manifests from a new run.

## Testing Strategy

- Change one input byte, lock, precision or seed and require a new identity. Change wall time or work location and require the same identity.
- Interrupt before and after each rename. Confirm old receipts remain usable or the incomplete generation is rejected and restored. Race two writers and test an intentionally stale lock.
- Verify help outside a checkout, package location independence, labelled output routing and path confinement. Pipe stdout through a single JSON decoder and check stderr against event and error schemas. Inject a secret marker and ensure it is absent everywhere.

## Open Questions

None. The supported concurrency boundary is a single local filesystem.

## References

- [Starting manifest implementation](../../python/jepa_pusht/provenance.py)
- [Command surface](../spec/02-public-api.md#commands)
- [Evidence records](RFC-0011-release-evidence.md#registry)
