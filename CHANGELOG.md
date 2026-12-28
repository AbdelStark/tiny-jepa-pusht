# Changelog

## Unreleased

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
on each table. No version in this log claims a measured stable release.

## 0.2.0 source baseline

The [baseline record](docs/spec/11-baseline.md#starting-point) identifies
the original source, unmeasured web model, v2 planner and reference vectors.
