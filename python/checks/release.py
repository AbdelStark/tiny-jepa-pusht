"""Fail closed on incomplete research or authorization, then verify the final release directory."""

from __future__ import annotations

import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

from checks import bench, docs, package
from checks.archives import checksums, directory_files, unpack
from checks.candidate import retain
from jepa_pusht.bundle import validate_bundle
from jepa_pusht.distribution import INVENTORY, cleared
from jepa_pusht.errors import StageError
from jepa_pusht.gate import verified_evidence
from jepa_pusht.motion import GATE, GRAPH
from jepa_pusht.motion import verify as verify_motion
from jepa_pusht.native import library_path
from jepa_pusht.provenance import (
    COMMIT,
    LOCKS,
    checked_ref,
    fields,
    git_state,
    read_json,
    ref,
    reservation,
    resolve_output,
    resolve_root,
    sha256_file,
    verify_ref,
    write_bytes,
    write_json,
)
from jepa_pusht.records import exact, require
from jepa_pusht.report import render

MANIFEST = "release.json"
CHECKSUMS = "SHA256SUMS"
NOTES = "CHANGELOG.md"
MODULE = "web/jepa_pusht.wasm"


def tag(refname, version, *, protected, trusted):
    require(protected and trusted, "source", "E_GATE")
    require(
        bool(re.fullmatch(r"1\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)", version))
        and refname == "refs/tags/v" + version,
        "tag",
        "E_GATE",
    )


def prerequisites(root):
    errors = []
    timings = []

    def check(key, action):
        try:
            if not action():
                errors.append(key)
        except (StageError, ValueError, OSError):
            errors.append(key)

    check("clean revision", lambda: not git_state(root)[1])
    check(
        "stable version and notes",
        lambda: (
            docs.versions(root).startswith("1.")
            and f"## {package.VERSION} " in (root / NOTES).read_text()
        ),
    )
    check("motion study", lambda: bool(verify_motion(root)))
    check("v1.0 scientific gate", lambda: verified_evidence(root, promote=True)[0]["passed"])
    check("report", lambda: bool(render(root, check=True)))
    check("model card and decision", lambda: retain(root, check=True) is None)
    check("asset review", lambda: cleared(root))
    check("released bundle", lambda: validate_bundle(root / "web", root=root, release=True))
    check(
        "approved timing pair",
        lambda: timings.extend(bench.approved(root)) is None and len(timings) == 2,
    )
    if errors:
        raise SystemExit("E_GATE Release blocked by " + ", ".join(errors) + ".")
    return timings


def manifest(root, artifacts, timings, previous=None):
    commit, dirty = git_state(root)
    require(not dirty, "dirty", "E_GATE")
    return dict(
        schema=1,
        kind="release",
        version=docs.versions(root),
        commit=commit,
        target=package.target(),
        locks=[ref(root / n, n) for n in LOCKS],
        model=ref(root / GRAPH, GRAPH),
        module=ref(root / MODULE, MODULE),
        policy=ref(root / GATE, GATE),
        artifacts=artifacts,
        timings=timings,
        notices=ref(root / INVENTORY, INVENTORY),
        previous=previous,
    )


def source_refs(obj):
    for field in ("locks", "timings", "artifacts"):
        require(isinstance(obj[field], list), field)
    exact([checked_ref(r)["path"] for r in obj["locks"]], list(LOCKS), "locks")
    refs = [checked_ref(obj[k]) for k in ("model", "module", "policy", "notices")]
    exact([r["path"] for r in refs], [GRAPH, MODULE, GATE, INVENTORY], "sources")
    timings = [checked_ref(r)["path"] for r in obj["timings"]]
    require(
        timings
        in [
            [f"docs/timings/{i}/model-{runtime}.json" for runtime in bench.RUNTIMES] for i in (1, 2)
        ],
        "timings",
    )
    return [*refs, *obj["locks"], *obj["timings"]]


def verify_download(directory, version, commit, digest):
    """Use a checksum digest transported separately from the downloaded directory."""
    exact(sha256_file(resolve_output(directory, CHECKSUMS)), digest, "checksums_digest")
    obj = fields(
        read_json(resolve_output(directory, MANIFEST)),
        "version commit target locks model module policy artifacts timings notices previous",
        kind="release",
    )
    exact([obj["version"], obj["commit"]], [version, commit], "source")
    require(isinstance(commit, str) and COMMIT.fullmatch(commit) is not None, "commit")
    require(obj["previous"] is None or isinstance(obj["previous"], str), "previous")
    source_refs(obj)
    require(
        isinstance(obj["target"], str) and bool(re.fullmatch(r"[a-z0-9_-]+", obj["target"])),
        "target",
    )
    expected = sorted(
        [
            package.WHEEL,
            package.CRATE,
            package.SOURCE,
            package.DOCS,
            package.SITE,
            f"native-{version}-{obj['target']}.tar.gz",
            NOTES,
        ]
    )
    exact([checked_ref(r)["path"] for r in obj["artifacts"]], expected, "archives")
    directory_files(directory, [*expected, MANIFEST, CHECKSUMS])
    for item in obj["artifacts"]:
        verify_ref(resolve_output(directory, item["path"]), item)
    require(
        (directory / CHECKSUMS).read_bytes() == checksums(directory, [*expected, MANIFEST]),
        "checksums",
    )
    return obj


def stage(root):
    timings = prerequisites(root)
    assets = package.sources(root)
    packages = resolve_output(root, "build/package")
    parent = resolve_output(root, "build/release")
    with (
        reservation(parent),
        tempfile.TemporaryDirectory() as work,
        tempfile.TemporaryDirectory(dir=parent.parent) as temp,
    ):
        scratch = Path(work).resolve()
        package.verify(root, packages, assets, scratch / "source")
        dest = Path(temp) / "release"
        dest.mkdir()
        for name in sorted(package.expected(assets)):
            shutil.copyfile(packages / name, dest / name)
        shutil.copyfile(root / NOTES, dest / NOTES)
        entries = [ref(p, p.name) for p in sorted(dest.iterdir())]
        record = manifest(root, entries, timings)
        write_json(dest / MANIFEST, record)
        names = [*[row["path"] for row in entries], MANIFEST]
        write_bytes(dest / CHECKSUMS, checksums(dest, names))
        digest = sha256_file(dest / CHECKSUMS)
        actual = verify_download(dest, record["version"], record["commit"], digest)
        exact(actual, record, "release")
        package.unpack_all(root, dest, assets, scratch / "final")
        validate_bundle(scratch / "final" / package.SITE, root=root, release=True)
        audit(root, dest, digest)
        if parent.exists():
            exact(
                verify_download(parent, record["version"], record["commit"], digest),
                record,
                "immutable",
            )
        else:
            dest.rename(parent)
    print("Verified build/release/SHA256SUMS", digest)


def audit(root, directory, digest):
    """Verify a sealed release on a different host. Never execute transferred files."""
    commit, dirty = git_state(root)
    require(not dirty and cleared(root), "source", "E_GATE")
    record = verify_download(directory, docs.versions(root), commit, digest)
    for item in source_refs(record):
        verify_ref(resolve_output(root, item["path"]), item)
    require((directory / NOTES).read_bytes() == (root / NOTES).read_bytes(), "notes", "E_INTEGRITY")
    exact(record["target"], "aarch64-apple-darwin", "target")
    assets = package.sources(root)
    native = assets.pop(package.native_name())
    del native[library_path().name]
    name = f"native-{record['version']}-{record['target']}.tar.gz"
    library = "libjepa_pusht.dylib"
    assets[name] = {**native, library: None, "jepa-plan": None}
    with tempfile.TemporaryDirectory() as work:
        scratch = Path(work).resolve()
        package.unpack_all(root, directory, assets, scratch)
        validate_bundle(scratch / package.SITE, root=root, release=True)
        timings = bench.audit_archived(root, scratch / name / library)
        exact(record["timings"], timings, "timings")
    print("Verified archived binaries, recorded timings and source against", digest)


def site(root, previous, destination, digest=None):
    """Stage a complete verified archive or a noninteractive withdrawal page in an empty location."""
    require(not destination.exists() and not destination.is_symlink(), "destination")
    if previous is None:
        write_bytes(
            destination / "index.html",
            b'<!doctype html><html lang="en"><title>Demo withdrawn</title><p>The Push-T demo has been withdrawn.</p></html>\n',
        )
        return
    commit, dirty = git_state(root)
    require(not dirty and cleared(root), "source", "E_GATE")
    release = verify_download(previous, docs.versions(root), commit, digest)
    for item in source_refs(release):
        verify_ref(resolve_output(root, item["path"]), item)
    web = {name: (root / "web" / name).read_bytes() for name in package.WEB}
    for name in package.LICENSES:
        web[name] = (root / name).read_bytes()
    unpack(previous / package.SITE, destination, web)
    bundle = validate_bundle(destination, root=root, release=True)
    for key in ("model", "module"):
        exact(bundle[key]["sha256"], release[key]["sha256"], key)


if __name__ == "__main__":
    root = resolve_root(Path.cwd())
    if sys.argv[1:] == ["tag"]:
        tag(
            os.environ["RELEASE_REF"],
            docs.versions(root),
            protected=os.environ.get("PROTECTED") == "true",
            trusted=os.environ.get("TRUSTED") == "true",
        )
    elif sys.argv[1:] == ["audit"]:
        audit(root, root / "build/transfer", os.environ["CHECKSUMS_SHA256"])
    elif sys.argv[1:] == ["site"]:
        site(root, root / "build/download", root / "build/site", os.environ["CHECKSUMS_SHA256"])
    elif sys.argv[1:] == ["withdraw"]:
        site(root, None, root / "build/site")
    elif len(sys.argv) == 1:
        stage(root)
    else:
        raise SystemExit("Invalid release command")
