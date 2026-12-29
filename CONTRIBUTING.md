# Contributing to Tiny JEPA for Push-T

Start with the [implementation tracker](docs/roadmap/IMPLEMENTATION.md)
and [specification](SPEC.md). Link one issue, cite the affected decision
and describe the smallest observable change. A change to a contract needs
a matching chapter and RFC edit. Respect the [code of conduct](CODE_OF_CONDUCT.md).
Send vulnerabilities through [private intake](SECURITY.md#private-reporting).
The [contributor guide](AGENTS.md) has a single-test example and a map of
the source tree. Give each commit an imperative subject and explain any
change to a public contract in its body.

## Before review

1. Follow [provisioning](docs/REPRODUCE.md#provisioning). Run `make check`
   from the root with downloads disabled. Reproduce the failure first.
   Add a focused regression for the public entry point and edge cases.
2. Run `make review` on a clean tree for runtime, rendering, page or package
   changes. Compare committed and rebuilt module results. For a runtime
   change, commit the source first so the receipt identifies that commit.
   Run `make wasm`, inspect the byte changes and commit the regenerated
   receipt separately before the full review.
3. Include commands, results, errors and skipped checks in the review.
   State version, schema, ABI, security, dependency, licence, migration,
   byte and measurement effects. Run `git diff --check`. Exclude `work/`,
   personal paths, credentials, downloaded weights and local checkpoints.
4. For intentional fixture changes supply the old and new SHA-256 values,
   the changed input domain and the reason. Replay the old corpus first.
   Generate with `uv run --frozen jepa-pusht fixture` in `python/`. Show that
   unaffected cases match and repeat generation to check bytes. Request
   independent review of golden files, dependencies and trust boundaries.
5. For measurements preserve clean producer commits and the pre-test freeze
   in history. Merging must retain those commits. Report failed measurements
   with the same denominator. Never tune on the test set. Only the
   [promotion and release checks](docs/REPRODUCE.md#release-verification)
   qualify a controller for distribution.

## Compatibility and corrections

The package, crate and tag versions move together. Patch changes preserve
accepted outputs. A compatible new command is a minor change. A different
plan for a previously valid input requires a major release, migration and
golden review. A new binary layout needs a wire version. A task sampling
change needs a new protocol and separate outcomes.

For example, to replace an option in 1.2, document its replacement, reason
and removal date in the API, changelog and release notes. Warn on stderr or
once per Python call site. Keep both paths through 1.3 and 1.4 and for at
least six months. Removal can first occur in a later major after both
conditions hold. Before 1.0, document incompatible changes in the next
minor with tested commands. Security mitigations may apply immediately.

Correct published evidence with an addendum, a new revision and links to
affected artifacts. Preserve original bytes and explain which conclusions
changed. The [support policy](SECURITY.md#support) covers the latest stable
minor. Contributions use the existing [MIT grant](LICENSE). Keep third-party
terms in [NOTICE](NOTICE) and update the [inventory](docs/distribution.json).
