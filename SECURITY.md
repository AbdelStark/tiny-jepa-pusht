# Security policy

## Private reporting

[Report a vulnerability privately](https://github.com/AbdelStark/tiny-jepa-pusht/security/advisories/new)
while signed in. The [security overview](https://github.com/AbdelStark/tiny-jepa-pusht/security)
also links to the form. Use the private channel for affected inputs, native
crashes, malicious models, browser incidents and compromised builds. Keep
reproducers and sensitive details out of public issues and pull requests.

Include the affected release or commit, operating system, entry point,
full-file digest, observed impact, expected behaviour and the smallest safe
reproducer. Prefer a synthetic file and a redacted diagnostic code. Omit
credentials, signed URLs, raw training data, checkpoints and personal data.
Coordinate any transfer of suspect bytes through the report first.

## Response

The maintainer acknowledges reports within five business days. We triage
reachability, affected versions, data exposure and possible mitigations in
the private report. Limit access to the response team, preserve digests and
logs, and agree on a disclosure timeline with the reporter. Check related
packages, release files, cached assets and mirrors before declaring the
incident contained.

- For an exposed token, the owner immediately revokes it, rotates dependent
  secrets, audits available access logs and invalidates affected builds.
  Removing the string from history alone leaves the credential usable.
- For a suspect model, input or page, suspend distribution of the whole
  affected bundle. Quarantine evidence by digest. Restore the last verified
  archive or withdraw the page until a replacement passes the release checks.
  Recompute dependent labels and results if an input changed.
- For a parser or runtime fault, reduce the private case, add a safe regression
  and check all hosts. Disable unsafe behaviour immediately when necessary.

Publish the fix under a new immutable version. Coordinate a redacted advisory
with affected ranges, digests, workarounds, upgrade steps and credit by
consent. Never reuse a version or quietly replace an archive.

## Support

We patch the latest stable minor. Older versions require an upgrade.
Verify the complete signed archive before serving either page. The results
page checks comparison and replay lengths and digests before displaying
measurements. Those checks detect mixed deployments or corrupt responses.
They cannot protect against replacement of the page and its verifier.
Roll back the entire site together on a mismatch.
The controller is an offline research demonstration for simulated Push-T.
It has no validated physical actuation or safety envelope. Review the
[trust boundaries](docs/spec/06-security.md#local-boundaries) before opening
artifacts or loading native code.
