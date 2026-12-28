# Changelog

## 1.1.0 (2026-12-28)

- The [motion student](models/z96_motion.md) replaces the default demo
  graph. Two coordinates track accumulated commands. Its 182,384 bytes
  use wire version 2 and the existing search and runtime interfaces.
- [Paired evaluation](docs/rfcs/RFC-0013-motion-student.md) compares both
  versions on 950 additional episodes from 19 existing demonstration
  sources. Mean success over three planner seeds rose from 42.4% to 68.8%.
  A straight pusher still won on 190 generated pushes, 75 hits to 50.
- The [results page](https://abdelstark.github.io/tiny-jepa-pusht/evidence.html)
  shows the controller comparisons and all 50 paired simulator replays.
  The two simulators have different dynamics. Keep their results separate.
- Added [rebuild and replay commands](docs/REPRODUCE.md#motion-student),
  ordered outcomes, a second promotion check and five full-plan vectors.

### Migration from 1.0.0

Use `models/z96_motion.jepa` for the new controller. For the original
plan bytes, keep `models/z96_int8.jepa`, the same frames, solver and seed.
The [original release](https://github.com/AbdelStark/tiny-jepa-pusht/releases/tag/v1.0.0)
retains its timing records, 211/500 test score and complete static site.
Deploy the entire matching site archive together. No ABI or file conversion
is required. No public call is deprecated.

## 1.0.0 (2026-12-28)

The [frozen controller](models/z96_int8.md) uses 182,384 bytes. Its
[measurement records](README.md#measurements) include 211 successes in
500 test tasks and zero for the zero-action control. The tasks share 19
demonstrations. The demo exposes 50 of the states. Treat the intervals
as descriptive. The separate 50-task comparison yielded 27 student and
46 teacher successes. Forty-four tasks share a training demonstration.

- Reproduce the 96-dimensional controller from the CPU training recipe.
  The measured graph SHA-256 is
  `bed90a3f5b499cc278138cc8852e937cd0043f68ed504d3ffbb28c7168cf8772`.
- Replay [18 plans](fixtures/golden.json) across three engines, including
  the original baseline vectors. The browser runs on the local device.
  Its contact physics and task outcomes are diagnostic.
- Verify the [paired timings](docs/REPRODUCE.md#release-timing-and-identity)
  against the distributed binaries. The [selection policy](models/gate.json)
  was frozen at `8458ec1ec5616ee199ac19a191de869d12f58be6` before the
  official and test evaluations.
- Validate source pins, split demonstrations before scaling, bind teacher
  labels to receipts, record the projection, and separate development
  selection from frozen test evaluation.
- Enforce v2 file bounds, typed host calls and full plan parity across the
  reference, native and browser implementations. Reject previously accepted
  invalid shapes, unknown fields, unsafe paths and ambiguous switches.
- Add a local worker demo, recovery tests, measured result validation,
  packaging checks and a private reporting route.

### Migration from the 0.2.0 baseline

Keep prior runs read-only. Reprovision with `make setup native`, use a fresh
work directory, then run `make check`. The [research sequence](docs/REPRODUCE.md#measurement-order)
builds new training-only statistics, labels, checkpoints and results.
Legacy scalers and filename-only caches cannot prove their training split.
Retain existing valid v2 files for replay. Use an absolute `JEPA_NATIVE_LIB`
for installed calls. Use `--label` for diagnostic evaluation overrides.
There are no pending deprecations.

Release evidence belongs with the freeze commit, model card, task records,
paired timings and [checked artifacts](docs/REPRODUCE.md#release-verification).
Publish corrections under a new version, with original hashes and the impact
on each table. The v1.0.0 native package targets `aarch64-apple-darwin`.
Other hosts can build from source. Use the
[installation guide](docs/REPRODUCE.md#installation-and-packaging) and
verify the complete download against its versioned checksum file.

## 0.2.0 source baseline

The [baseline record](docs/spec/11-baseline.md#starting-point) identifies
the original source, unmeasured web model, v2 planner and reference vectors.
