# 09. Release and versioning

## Milestones

The source packages start at 0.2.0. Milestone numbers refer to the product,
independently of the binary format and evidence schema.

| Milestone | Exit condition |
| --- | --- |
| `v0.3` | Reproducible CPU install, offline checks, validated data and graph boundaries, versioned stage primitives, three-way integer vectors and stable host contracts. No measured model required. |
| `v0.4` | Verified labels, full training and export, honest diagnostics, simulator integration, evidence validator and a frozen development candidate. No release claim from a development score. |
| `v1.0` | All [release criteria](00-overview.md#release-criteria), real paired runs, rights review, reviewed static bundle, packaging, timing records, documentation and rollback rehearsal. |
| `v1.1` | [Motion gate](00-overview.md#motion-release), original vectors plus the new graph, paired local traces, release-host timings and a signed replacement bundle. |

Milestones are delivery groups. Specific prerequisites govern merges. A
failed scientific gate keeps v1 open even when all software tests pass.

## Compatibility

Use [semantic versioning](https://semver.org/spec/v2.0.0.html) for the
Python distribution, `__version__`, crate and tag `vMAJOR.MINOR.PATCH`
in lockstep. Patch releases preserve public signatures, exit codes, output
types and accepted plan bytes. Minor releases add compatible capabilities.
A changed plan for an already valid input, removed option, changed enum
meaning or ABI layout requires a major release and explicit migration.
Rejecting a previously accepted invalid input is a documented fix.

Changing the default demo graph changes one input. An explicit v1.0 graph
with identical images, seed and solver must produce the old plan bytes.
A new protocol cannot overwrite the previous task records. Cite both the
tag and graph digest when reporting measurements.

**DEPRECATION.** Announce a replacement, rationale, warning and earliest
removal in `CHANGELOG.md`, API docs and release notes. Keep the old path
for at least two subsequent minor versions and six months after notice,
then remove only at a major. Emit one `DeprecationWarning` per Python call
site or a structured CLI warning, never into machine stdout. Before 1.0
record incompatible changes with tested migration commands in the next
minor. Security fixes may disable unsafe behaviour immediately with an advisory.

**INDEPENDENT-VERSIONS.** A new binary layout or meaning requires a new
wire version and reader fixtures. Preserve valid v2 files for 1.x. New
required record fields, new meanings or a changed task sampling rule
require a schema or protocol increment, migration tests and separate result
groups. Never rewrite historical measurements under a new protocol.
Additive optional metadata belongs in `extensions`.

## Dependency contract

Use the [Python project](../../python/pyproject.toml) with its [lock](../../python/uv.lock),
[crate manifest](../../rust/Cargo.toml) and [lock](../../rust/Cargo.lock),
and [browser test lock](../../package-lock.json). The constraints below
specify the direct dependencies. Transitives, marker-specific versions,
sources and integrity hashes are fixed by the three locks. Refresh locks
only in a reviewed change with dependency, licence and parity diffs.
Verify producer locks against the original commits. During lockstep release
preparation allow only the local package version line in the two package
locks to move from the producer version to the current source version.
This keeps the measured dependency bytes fixed across a release bump.

| Constraint for v1 | Why |
| --- | --- |
| Python `>=3.11,<3.14`, reference `3.12.16`, `uv==0.14.0`, `setuptools==84.2.1` | built-in TOML, tested wheel range, frozen dependency resolution and isolated licence metadata generation. Verify 3.11 and 3.13 separately before advertising. |
| `numpy>=1.26` | PCG64 sampling, numeric arrays, symmetric eigensolver and vector reference. Pin the resolved build for measurement. |
| `torch>=2.4`, `torchvision>=0.19` | paired CPU builds selected together in the lock for training and teacher imports |
| `transformers>=4.50,<5` | strict vision transformer state keys at locked 4.57.6 |
| `stable-worldmodel==0.1.1` | dataset-mode evaluator, renderer, teacher and CEM API define a single protocol |
| `opencv-python-headless>=4.9`, `pygame>=2.6,<2.7`, `pymunk>=7,<8` | area resize, raster renderer and matching contact physics |
| `imageio==2.37.2`, `shapely==2.1.2` | required visual-wrapper and geometry imports missing from the starting lock. [Isolated check](11-baseline.md#environment) confirms the pair. |
| `matplotlib>=3.9` | offline report figure with a noninteractive backend |
| `pyyaml==6.0.5` in the locked environment | Read citation and workflow metadata during offline verification without executing document tags. |
| `pytest>=8`, `ruff>=0.12`, `mypy>=1.14,<2` | test discovery, lint rules, strict package types and runtime comparison of the three source-pinned interfaces |
| Rust toolchain `1.99.1`, edition 2021, `sha2>=0.10,<0.11` without defaults | locked builds, slice chunk API, native and `wasm32-unknown-unknown` target, digest implementation shared by targets |
| Node `22.24.0` for CI, npm `10.x` with lock format 3, `playwright==1.63.0` and its matching Chromium build | native ES modules, BigInt, consistent browser tests. The page has no third-party JS dependency. |
| `@biomejs/biome@2.6.12` | Format and lint browser and test JavaScript offline. Use the separate [development lock](../../tools/package-lock.json) so the checker never enters a measured environment or the site. |
| POSIX build host, Bash `>=3.2`, Make `>=3.81`, Git `>=2.30`, jq `>=1.6` | recipe shell, existing make expressions, source provenance and JSON rule checks in the release job and its tests |

Pin reusable CI steps by immutable commit matching the existing interface
generations for checkout v4, environment setup v6, Rust cache v2, Node setup
v7, archive upload and download v4, page artefact v3 and deploy v4.
Disable automatic package caching during release verification. Record the
reviewed version beside each revision in the [workflows](../../.github/workflows/).
The read-only Scorecard v2 check reports maintenance risks on main without
publishing results or participating in release qualification.
Review action updates weekly. For the three measured locks, review security
updates separately and requalify changes against the producer evidence.
The [research source pins](../rfcs/RFC-0001-inputs-and-tasks.md#pins) are
separate. No remote service or model download belongs in default tests.

## Contribution and release

Start from an issue and its accepted contract. Include a focused regression
test, migration and compatibility impact, data/byte changes, exact commands
and results in the pull request. Never commit private run paths or large
work directories. Require review of changed evidence, dependencies, trust
boundaries and golden updates. Maintain `CONTRIBUTING.md`, `SECURITY.md`,
`CITATION.cff`, `CHANGELOG.md` and the model card together with the
[release checklist](../rfcs/RFC-0012-delivery.md#distribution).
Only publish immutable versions from a reviewed clean commit. Keep a
checksum inventory and prior complete web bundle for rollback. Never move
a tag or replace an archive in place.
