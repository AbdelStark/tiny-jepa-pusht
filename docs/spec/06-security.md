# 06. Security

## Trust model

A contributor can supply a malformed file, TOML name, task or change to a
build script. A cache or static asset can be stale. An upstream host can
return arbitrary bytes. A process may be interrupted between writes.
Maintainers trust the reviewed source revision and build environment.
A native shared library, compiler or module is executable code. A hash
inside a file detects corruption and does not attest who produced it.
The project provides local inference, with no multi-tenant isolation or
protection against a compromised host or malicious code running as its owner.

## Acquisition

**PIN-FIRST.** Only `data` may fetch research inputs. Use fixed HTTPS
origins, immutable revisions and [file lengths and digests](../rfcs/RFC-0001-inputs-and-tasks.md#pins).
Verify TLS, permit at most five HTTPS redirects for public artifact delivery
and send no cookies or credentials. Reject userinfo, non-HTTPS locations
and local/private destinations. Use a 30 s connect/read timeout and 10 min
whole-file deadline. Retry at most twice after 1 s and 2 s for timeout,
connection reset, 429 or 5xx within the deadline. Reject other errors,
oversize or wrong hashes immediately. Stream to an exclusive sibling file,
verify and rename. Recheck cached bytes before use. Do not log signed URLs.
These limits bound a failed download of the largest 72,290,721-byte input.

## Local boundaries

| Boundary | Invariant and rejection |
| --- | --- |
| Files | **CONTAIN.** Resolve generated names under the designated root. Reject symlink escapes, traversal, absolute manifest paths and output/input aliases. Use exclusive temporary files and one writer. Explicit CLI input paths are operator-selected. Output writes must never replace a source file. |
| Checkpoints | **WEIGHTS.** Accept only pinned teacher files or a trusted local run with matching hashes. Load on CPU with `weights_only=True`, check keys, shapes, bounds and finite contents strictly. Never import config targets or fall back to unrestricted deserialisation. Restricted loading still needs trusted input [by design](https://docs.pytorch.org/docs/2.16/notes/serialization.html#weights-only-security). |
| Arrays | **NO-OBJECTS.** Validate member names, declared sizes, shapes and expected element counts before allocation. Use [non-pickle array loading](https://numpy.org/doc/stable/reference/generated/numpy.load.html) and uncompressed numeric shards. Refuse object arrays, extra entries, duplicate names and excessive expansion. |
| Graph | **CHECK-FIRST.** Enforce [resource and tensor bounds](03-data-model.md#graph-and-plan) before decoding, check offset arithmetic at 32-bit width and validate semantic ranges after the digest. A new valid digest grants no extra privileges. |
| Native calls | **BORROW.** Host bindings check exact input types, lengths, live handles and disjoint output storage. Raw callers own pointer validity. `JEPA_NATIVE_LIB` must designate an explicit trusted absolute regular file. Do not search the current directory. |
| Browser | **LOCAL.** Load only same-origin static assets. Check response status, size, bundle identities and task structure before enabling controls. Restrict scripts and workers to self, permit module compilation only as needed and prohibit remote connections, plugins, framing where supported and base rewrites. Insert error text via text nodes. |
| CI | **NO-SECRETS.** Untrusted changes run read-only, without deployment keys, persisted credentials or trusted write caches. Pin reusable steps by full revision. Only reviewed release jobs receive narrowly scoped publish rights during the publish step. Never execute descriptions or branch names as shell code. |

## Distribution

Keep project code and documentation under the existing [MIT grant](../../LICENSE).
Carry its notice into source, package and demo distributions. Inventory the
simulator port and upstream notices, dataset, teacher, tasks, derived model,
runtime and included dependencies separately. Record `{asset:Path,source:string,
revision:string,license:string,notice:Path,reviewed_by:string,redistribute:bool}`
per item. Link the [dataset card](https://huggingface.co/datasets/JU9999/lewm_pusht_64px)
and [teacher card](https://huggingface.co/quentinll/lewm-pusht) and retain
evidence at pinned revisions. A missing review or permission blocks that
distribution. A required blocked asset stops v1. Keep raw data, teacher
weights, training checkpoints, caches, signed links and secrets out of the
release. Scan the staged file list and archives, including the static bundle.

## Disclosure

The maintainer must verify a working private reporting route and document it
in `SECURITY.md` before release. Do not direct sensitive reports to public
issues. Request affected version, digest and a minimal private reproducer.
Acknowledge within five business days, triage affected surfaces, restrict
access, prepare a regression test and patched release, then coordinate a
redacted advisory. Revoke exposed credentials immediately through the owner.
For a suspect model, withdraw its distribution, preserve evidence and
restore the last verified bundle. Support the latest stable minor with
patches and publish affected ranges and upgrade instructions.
