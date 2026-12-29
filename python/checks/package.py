"""Stage local archives. A package inventory alone never authorizes publication."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from email.parser import BytesParser
from pathlib import Path

from checks import docs
from checks.archives import checksums, directory_files, pack, unpack
from checks.evidence import check
from jepa_pusht import __version__ as VERSION
from jepa_pusht import motion
from jepa_pusht.bundle import validate_bundle
from jepa_pusht.distribution import check_staged_notices
from jepa_pusht.fixtures import BLACK_HASH, GOLDEN, SMOKE
from jepa_pusht.native import library_path
from jepa_pusht.provenance import (
    LOCKS,
    decode,
    git_state,
    read_json,
    ref,
    reservation,
    resolve_output,
    resolve_root,
    write_bytes,
    write_json,
)
from jepa_pusht.records import exact, require
from jepa_pusht.registry import GRAPH, REGISTRY
from jepa_pusht.results import GATE

BASE = f"jepa_pusht-{VERSION}"
WHEEL = BASE + "-py3-none-any.whl"
SOURCE = BASE + ".tar.gz"
CRATE = BASE + ".crate"
SITE = f"site-{VERSION}.tar.gz"
DOCS = f"documentation-{VERSION}.tar.gz"
LICENSES = ("LICENSE", "NOTICE")
PYTHON = [
    "__init__",
    "acquisition",
    "bundle",
    "cli",
    "data",
    "distribution",
    "errors",
    "evaluate",
    "export",
    "fixedpoint",
    "fixtures",
    "format",
    "gate",
    "integer",
    "labels",
    "metrics",
    "motion",
    "native",
    "pipeline",
    "prng",
    "provenance",
    "quant",
    "records",
    "registry",
    "render",
    "report",
    "results",
    "spec",
    "student",
    "teacher",
    "train",
]
RUST = [
    "ffi",
    "fixedpoint",
    "format",
    "lib",
    "model",
    "planner",
    "prng",
    "sha256",
    "sim",
    "bin/jepa-plan",
]
WEB = [
    "app.js",
    "assets.js",
    "base.css",
    "comparison.json",
    "evidence.css",
    "evidence.html",
    "evidence.js",
    "replays.json",
    "bundle.json",
    "favicon.svg",
    "index.html",
    "jepa_pusht.wasm",
    "model.jepa",
    "runtime.js",
    "session.js",
    "style.css",
    "tasks.json",
    "worker.js",
]
SMOKE_FILES = (SMOKE, "fixtures/black.rgb", "fixtures/white.rgb")


def target():
    version = subprocess.check_output(["rustc", "-Vv"], text=True)
    (name,) = re.findall(r"^host: ([a-z0-9_-]+)$", version, re.M)
    return name


def native_name():
    return f"native-{VERSION}-{target()}.tar.gz"


def binary_bytes(root, name):
    # The compiler can hard-link this read-only input to the binary under deps/.
    path = resolve_output(root, "rust/target/release") / name
    require(path.is_file() and not path.is_symlink(), "binary")
    binary = path.read_bytes()
    require(os.fsencode(root.resolve()) not in binary, "build_path")
    return binary


def sources(root):
    def get(name):
        return resolve_output(root, name).read_bytes()

    notices = {n: get(n) for n in LICENSES}
    files = [f"jepa_pusht/{m}.py" for m in PYTHON] + [
        "jepa_pusht/labels.pyi",
        "jepa_pusht/render.pyi",
        "jepa_pusht/teacher.pyi",
        "jepa_pusht/py.typed",
        "README.md",
        "pyproject.toml",
    ]
    py = {n: get("python/" + n) for n in files}
    rust = [
        "Cargo.toml",
        "Cargo.lock",
        "include/jepa_pusht.h",
        "tests/random.jepa",
        *[f"src/{m}.rs" for m in RUST],
    ]
    crate = {n: get("rust/" + n) for n in rust}
    require(crate["tests/random.jepa"] == get(SMOKE), "crate_fixture")
    require("JEPA_NATIVE_LIB" not in os.environ, "override")
    lib = library_path()
    native = {
        lib.name: binary_bytes(root, lib.name),
        "jepa-plan": binary_bytes(root, "jepa-plan"),
        "jepa_pusht.h": crate["include/jepa_pusht.h"],
        **{n: get(n) for n in SMOKE_FILES},
    }
    site = {n: get("web/" + n) for n in WEB}
    documentation = docs.build(root)
    for name in (
        GOLDEN,
        *LOCKS,
        "python/pyproject.toml",
        "python/configs/z96_int8.toml",
        "rust-toolchain.toml",
        "rust/.cargo/config.toml",
        "rust/Cargo.toml",
    ):
        documentation[name] = get(name)
    for name in (
        GRAPH,
        REGISTRY,
        GATE,
        motion.GRAPH,
        motion.REGISTRY,
        motion.GATE,
        motion.SUMMARY,
        "python/checks/adapt.py",
        "python/checks/motion_tasks.py",
        "python/checks/replay_motion.py",
        "python/checks/replays.py",
        "docs/results/size-success.svg",
        "docs/results/decision.json",
        "docs/timing-review.json",
    ):
        if (root / name).is_file():
            documentation[name] = get(name)
    for folder in ("results", "docs/timings", "docs/timings-candidate"):
        for path in (root / folder).rglob("*"):
            if path.is_file():
                name = path.relative_to(root).as_posix()
                require(path.suffix in (".json", ".jsonl"), "record")
                documentation[name] = get(name)
    return {
        SOURCE: {**py, **notices},
        CRATE: {**crate, **notices},
        native_name(): {**native, **notices},
        SITE: {**site, **notices},
        DOCS: documentation,
    }


def expected(assets):
    prefix = BASE + ".dist-info/"
    wheel = {n: b for n, b in assets[SOURCE].items() if n.startswith("jepa_pusht/")}
    wheel.update({prefix + "licenses/" + n: assets[SOURCE][n] for n in LICENSES})
    for name in ["METADATA", "WHEEL", "entry_points.txt", "top_level.txt", "RECORD"]:
        wheel[prefix + name] = None
    source = {
        **assets[SOURCE],
        "PKG-INFO": None,
        "setup.cfg": b"[egg_info]\ntag_build = \ntag_date = 0\n\n",
    }
    for name in [
        "PKG-INFO",
        "SOURCES.txt",
        "dependency_links.txt",
        "entry_points.txt",
        "requires.txt",
        "top_level.txt",
    ]:
        source["jepa_pusht.egg-info/" + name] = None
    crate = {**assets[CRATE], "Cargo.toml.orig": assets[CRATE]["Cargo.toml"], "Cargo.toml": None}
    return {
        **assets,
        SOURCE: {BASE + "/" + k: v for k, v in source.items()},
        CRATE: {BASE + "/" + k: v for k, v in crate.items()},
        WHEEL: wheel,
    }


def run(args, cwd, **extra):
    env = {
        **os.environ,
        "UV_OFFLINE": "1",
        "CARGO_NET_OFFLINE": "true",
        "HF_HUB_OFFLINE": "1",
        **extra,
    }
    for name in ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME"):
        env.pop(name, None)
    return subprocess.run(args, cwd=cwd, env=env, check=True, stdout=subprocess.PIPE).stdout


def compile_archives(root, dest, assets, work):
    epoch = subprocess.check_output(
        ["git", "log", "-1", "--format=%ct"], cwd=root, text=True
    ).strip()
    for name, files in assets.items():
        if name not in (SOURCE, CRATE):
            pack(dest / name, files)
            continue
        tree = work / name
        for path, raw in files.items():
            save = tree / path
            save.parent.mkdir(parents=True, exist_ok=True)
            save.write_bytes(raw)
            os.utime(save, (int(epoch), int(epoch)))
        if name == SOURCE:
            run(
                [
                    "uv",
                    "build",
                    "--offline",
                    "--no-create-gitignore",
                    "--no-build-logs",
                    "--python",
                    sys.executable,
                    "--sdist",
                    "--wheel",
                    "--out-dir",
                    dest,
                ],
                tree,
                SOURCE_DATE_EPOCH=epoch,
            )
            # The source builder timestamps generated metadata and the gzip header at build time.
            files = expected(assets)[SOURCE]
            source = work / "sdist"
            unpack(dest / name, source, files)
            (dest / name).unlink()
            pack(dest / name, {n: (source / n).read_bytes() for n in files})
        else:
            toolchain = tomllib.loads((root / "rust-toolchain.toml").read_text())["toolchain"][
                "channel"
            ]
            run(
                ["cargo", "+" + toolchain, "package", "--locked", "--offline"],
                tree,
                CARGO_TARGET_DIR=str(tree / "target"),
            )
            shutil.copyfile(tree / "target/package" / CRATE, dest / CRATE)


def unpack_all(root, dest, assets, work):
    for name, files in expected(assets).items():
        folder = work / name
        unpack(dest / name, folder, files)
        if name == WHEEL:
            folder = folder / (BASE + ".dist-info") / "licenses"
        if name in (SOURCE, CRATE):
            folder = folder / BASE
        check_staged_notices(root, folder)
    for metadata in (
        work / WHEEL / (BASE + ".dist-info") / "METADATA",
        work / SOURCE / BASE / "PKG-INFO",
    ):
        info = BytesParser().parsebytes(metadata.read_bytes(), headersonly=True)
        exact(
            [info[k] for k in ("Name", "Version", "License-Expression")],
            ["jepa-pusht", VERSION, "MIT"],
            "metadata",
        )
    validate_bundle(work / SITE, root=root)
    crate = work / CRATE / BASE
    manifest = tomllib.loads((crate / "Cargo.toml").read_text())
    exact(manifest["package"]["version"], VERSION, "crate_version")
    return work / native_name()


SMOKE_REPLAY = """
import os, sys
from email.parser import BytesParser
from pathlib import Path
import numpy as np
import jepa_pusht
from jepa_pusht.format import load
from jepa_pusht.integer import IntegerModel
from jepa_pusht.native import NativeModel,library_path
assert Path(jepa_pusht.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
assert jepa_pusht.__version__==sys.argv[1]
assert library_path()==Path(os.environ["JEPA_NATIVE_LIB"])
f=load("fixtures/random.jepa")
a=np.zeros((64,64,3),np.uint8)
b=np.full_like(a,255)
expected=IntegerModel(f).plan(a,b,0)
with NativeModel(f) as model:
    result,env=model.plan(a,b,0)
    assert expected.hash==result.hash==sys.argv[2] and result.cost==expected.cost==117440352
    assert env.shape==(25,2) and np.array_equal(expected.actions,result.actions)
"""


def installs(root, dest, native, work):
    lib = native / library_path().name
    data = decode(
        run(
            [
                "./jepa-plan",
                "--model",
                SMOKE,
                "--obs",
                SMOKE_FILES[1],
                "--goal",
                SMOKE_FILES[2],
                "--seed",
                "0",
            ],
            native,
        )
    )
    exact([data["plan_sha256"], data["cost"]], [BLACK_HASH[0], 117440352], "replay")
    for name in (WHEEL, SOURCE):
        environment = work / (name + ".venv")
        run(
            [
                "uv",
                "sync",
                "--offline",
                "--frozen",
                "--no-dev",
                "--no-install-project",
                "--python",
                sys.executable,
            ],
            root / "python",
            UV_PROJECT_ENVIRONMENT=str(environment),
        )
        exe = environment / "bin/python"
        run(
            ["uv", "pip", "install", "--offline", "--python", exe, "--no-deps", dest / name], native
        )
        run(["uv", "pip", "check", "--python", exe], native)
        run([environment / "bin/jepa-pusht", "--help"], native)
        run(
            [exe, "-I", "-c", SMOKE_REPLAY, VERSION, BLACK_HASH[0]],
            native,
            JEPA_NATIVE_LIB=str(lib),
        )
        print(f"Verified standalone {name} and {lib.name} on {BLACK_HASH[0]}", flush=True)
    toolchain = tomllib.loads((root / "rust-toolchain.toml").read_text())["toolchain"]["channel"]
    run(
        ["cargo", "+" + toolchain, "test", "--locked", "--offline"],
        work / "unpacked" / CRATE / BASE,
    )


def receipt(root, dest, names):
    commit, dirty = git_state(root)
    return dict(
        schema=1,
        kind="package",
        version=docs.versions(root),
        commit=commit,
        dirty=dirty,
        target=target(),
        locks=[ref(root / n, n) for n in LOCKS],
        artifacts=[ref(resolve_output(dest, n), n) for n in sorted(names)],
    )


def verify(root, dest, assets, work):
    names = sorted(expected(assets))
    directory_files(dest, [*names, "inventory.json", "SHA256SUMS"])
    record = receipt(root, dest, names)
    exact(read_json(dest / "inventory.json"), record, "inventory")
    require(
        (dest / "SHA256SUMS").read_bytes() == checksums(dest, [*names, "inventory.json"]),
        "checksums",
    )
    return unpack_all(root, dest, assets, work)


def build(root):
    check(root)
    assets = sources(root)
    dest = resolve_output(root, "build/package")
    with (
        reservation(dest),
        tempfile.TemporaryDirectory() as tmp,
        tempfile.TemporaryDirectory(dir=dest.parent) as stage,
    ):
        work = Path(tmp).resolve()
        pending = Path(stage) / "verified"
        pending.mkdir()
        compile_archives(root, pending, assets, work)
        names = sorted(expected(assets))
        write_json(pending / "inventory.json", receipt(root, pending, names))
        write_bytes(pending / "SHA256SUMS", checksums(pending, [*names, "inventory.json"]))
        directory = verify(root, pending, assets, work / "unpacked")
        installs(root, pending, directory, work)
        prior = Path(stage) / "prior"
        if dest.exists():
            directory_files(dest, [*names, "inventory.json", "SHA256SUMS"])
            previous = read_json(dest / "inventory.json")
            require(previous.get("kind") == "package", "previous")
            dest.rename(prior)
        try:
            pending.rename(dest)
        except BaseException:
            if prior.exists():
                prior.rename(dest)
            raise
    print(
        f"Verified {len(names)} local archives for {target()} in build/package. Publication requires release-check."
    )


if __name__ == "__main__":
    build(resolve_root(Path.cwd()))
