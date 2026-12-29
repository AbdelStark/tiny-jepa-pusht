# RFC-0012: Build, verification and distribution

- Status: Accepted
- Authors: @AbdelStark
- Created: 2026-12-28
- Target milestone: v1.0

## Summary

Separate fast offline verification, data-enabled measurement and protected
release jobs. Build one versioned set of packages and static assets from
reviewed source, with an explicit distribution inventory and rollback test.

## Motivation

At the [starting revision](../spec/11-baseline.md#environment) dependency
installation and missing evidence can fail before a change reaches its own
tests. A contributor fixing a rounding bug needs a clean offline test.
A release manager needs a hard failure when real evidence is absent.

## Goals

- Make a clean CPU checkout and the packaged public interface executable.
- Keep routine review independent of training while preserving a strict release check.
- Publish only a reviewed, inventoried, reproducible set of files.

## Non-Goals

- No automatic default-branch deployment, hosted model service, cross-platform binary wheel matrix or new registry accounts.

## Proposed Design

### Environment

Use the [dependency contract](../spec/09-release-and-versioning.md#dependency-contract).
Pin the reference interpreter and toolchain, add missing imports to the
project and refresh locks together. Provision CPU builds, the browser
compiler target and the locked test browser before offline checks. The
root `make setup` must explain the reference setup and fail on an unsupported
interpreter. `make help` lists actual targets and required inputs.
Keep `uv lock --check`, `uv sync --frozen`, `cargo ... --locked` and
`npm ci`. Install the source checker with `npm ci --prefix tools --ignore-scripts`.
Both npm installations belong to `make setup`. Verify imports, help and public replay from a clean wheel
installation and a source checkout. Record native library location, version
and digest without guessing the path relative to installed packages.

### Review gates

```text
make lint           -> Python, native and JavaScript formatting and lint
make types          -> strict package types, usage example and runtime stub checks
make test           -> test-python and test-rust
make parity         -> read-only comparisons on current module
make wasm           -> release module build with +simd128
make e2e            -> served page and failure cases
make docs           -> checked local document index and executable examples
make check          -> lint, types, test, parity, docs and fixture evidence checks
make review         -> check, clean module rebuild, repeat parity, e2e and packages
make bench          -> isolated native and module timing records
make package        -> source archive, wheel, crate and tested binary bundle
make release-check  -> full checks including reviewed evidence and staged artifacts
```

Run on pull requests and default-branch pushes. Keep independent Python,
native and browser jobs. Pin step revisions, select explicit versions,
set read-only permissions, no persisted checkout credentials, 30 min
timeouts per review job, cache keys by OS and lock digest and cancellation
of superseded runs. Never promote untrusted caches into a release.
Format and lint the source tree, check the Python package and public example
with strict settings, and run offline tests. Shard receipts hash the source of
`labels.py`, `render.py` and `teacher.py`. Ship their type interfaces in
adjacent `.pyi` files and compare the signatures with the live modules.
The interface check cannot inspect those modules' function bodies. Exercise them
with the label and rendering tests. Changing a producer still requires fresh
shards under [the label contract](RFC-0002-teacher-labels.md#proposed-design).
Check the committed browser module before compiling a fresh one. Compare
both to the same fixed vectors and exercise the real page. A changed
generated asset must have its input diff and a clean regeneration check.

Always run miniature positive and negative gate/report fixtures.
Before any real evidence exists, report that state explicitly. Once
a registry exists, validate every present record and its parents. A
declared candidate may lack later results until promotion. A declared
release must pass the full gate, report check and web identity check.
Never skip a broken real record just because a fixture passed.

### Documentation

`make docs` reads `SPEC.md`, chapters, RFCs, roadmap and contributor
documents. Build a deterministic local `build/docs/index.html` linking
included Markdown paths and their anchors. A static index with copied source
documents suffices. Require unique headings, resolvable local paths and
fragments, contiguous RFC numbering, complete RFC sections and supported
status metadata. Run the [replay example](../spec/02-public-api.md#minimal-replay)
and verify CLI help and make target names used in current run instructions.
Historical probes explicitly pinned to an earlier revision are exempt from
the current command check. Never require network access to verify links
to local files. Fail on stale generated tables when released.

Replace the old script quickstart and obsolete claims in `README.md`,
`python/README.md`, `docs/ARCHITECTURE.md`, `docs/FORMAT.md` and
`docs/REPRODUCE.md` with the current commands, two evidence tiers and
links to the normative decisions. Explain the offline path, cost of
acquisition and diagnosis of stale inputs. `CONTRIBUTING.md` specifies
the [review process](../spec/09-release-and-versioning.md#contribution-and-release).
Provide a verified confidential route in `SECURITY.md`, accessible conduct
and reporting guidance, a citation file and a changelog with versions,
migration, corrections and evidence links.

### Distribution

`make package` builds a wheel and source distribution, packaged crate,
native library, CLI, ABI header, static bundle and reviewed documentation.
Target the release runner's recorded native triple. Use platform tags
for native archives. Keep the pure Python package separate from the
shared library. Verify its public imports outside the checkout with an
explicit absolute library path. Include notices, model card, task definitions,
results, registry and checksums. No downloads during smoke tests.

```text
Release = {schema:1,kind:"release",version:string,commit:Commit,
  target:string,locks:Ref[],model:Ref,module:Ref,policy:Ref,
  artifacts:Ref[],timings:Ref[2],notices:Ref,previous:string?}
```

Exclude the release manifest from its own list. Include its digest in
the published checksum file. Verify staged artifacts by unpacking into
an empty directory. Check version agreement, a complete file allowlist,
absence of secrets, [licence records](../spec/06-security.md#distribution),
candidate gate, report, control-qualified timings and static bundle
identity. The approved host runs `make release-check` on clean source and
again at the reviewed tag. Do not register the measurement workstation to
accept remote jobs. Bind the release to the checksum digest in the
protected annotated tag. A separate read-only job tests the tagged source
and compares the transferred archives with the digest, sources and measured
library. The [handoff](../REPRODUCE.md#archive-handoff) treats the temporary
inventory branch as untrusted input. Fail closed on any mismatch.
A manual release step with scoped writes may attach only the verified
files to the immutable tag. Deployment is separately approved
and copies exactly the verified static archive. Keep the prior complete
bundle for a tested rollback. On first release withdraw the page if no
previous verified bundle exists. Never silently repoint a tag.

## Alternatives Considered

- Training in every review catches integration failures early but makes ordinary changes depend on large data and long-running experiments.
- Checking only committed binaries is fast but leaves source drift invisible. Test committed and rebuilt runtime separately.
- Shipping a native wheel per platform simplifies installation but requires a larger support matrix than this project has demonstrated.

## Drawbacks

Two test tiers can drift. Require the same validator and negative cases
in both. A separate library requires explicit installation guidance.
Distribution checks may block a scientifically valid result.

## Migration / Rollout

Repair the environment and fixture-only CI path first. Add docs, types
and package checks. Enable full release validation when the first registry
and measured records land. Preserve the existing manual deployment boundary.

## Testing Strategy

- Recreate an empty checkout on reference and supported boundary interpreters. Run `make check` after provisioning with network disabled. Confirm missing geometry or image imports fail setup.
- Break a heading, public annotation, rendered table and fresh module independently. Confirm each respective job fails. Exercise a candidate without results and a falsely declared release.
- Install staged archives outside the repository. Verify the raw plan vector, altered-checksum rejection, missing notice failure, version skew failure and dry-run rollback to a complete prior directory.

## Open Questions

- **Q1 resolved on 2026-12-28 by @AbdelStark.** The 16-core arm64 host with 48 GiB on AC power qualifies for the [reference workload](../spec/08-performance-budget.md#qualification). The [review](https://github.com/AbdelStark/tiny-jepa-pusht/blob/v1.0.0/docs/timing-review.json) binds all four [timing distributions](https://github.com/AbdelStark/tiny-jepa-pusht/blob/v1.0.0/docs/timings/summary.json) to the v1.0.0 binaries. Requalify after a host or binary change.
- **Q2 resolved on 2026-12-28 by @AbdelStark.** The [distribution inventory](https://github.com/AbdelStark/tiny-jepa-pusht/blob/v1.0.0/docs/distribution.json) and [notices](https://github.com/AbdelStark/tiny-jepa-pusht/blob/v1.0.0/NOTICE) cover the exported controller, replay states, simulator code and dependencies. Keep the upstream data and teacher checkpoint private. A changed input or distributed asset requires a new review.

## References

- [Starting build](../../Makefile) and [review workflow](../../.github/workflows/ci.yml)
- [Verification tiers](../spec/07-testing-strategy.md#verification-tiers)
- [Compatibility](../spec/09-release-and-versioning.md#compatibility)
- [Promotion](RFC-0011-release-evidence.md#promotion)
