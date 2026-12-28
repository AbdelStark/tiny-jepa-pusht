"""Time one caller on a pinned plan in fresh native and browser-module processes."""

from __future__ import annotations

import os
import platform
import resource
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from checks.parity import check_plan
from jepa_pusht.bundle import runtime_commit, validate_bundle
from jepa_pusht.fixtures import BLACK_HASH, CONTROL, GOLDEN, ORIGINAL
from jepa_pusht.format import load
from jepa_pusht.native import NativeModel, library_path
from jepa_pusht.provenance import (
    decode,
    describe_host,
    encode,
    fields,
    git_state,
    read_json,
    ref,
    resolve_output,
    resolve_root,
    sha256_bytes,
    sha256_file,
    utc_now,
    write_json,
)
from jepa_pusht.records import BUDGET, exact, integer, require, scalar
from jepa_pusht.registry import GRAPH, read_registry

RUNTIMES = ("native", "wasm")
MODELS = {"control": CONTROL, "model": GRAPH}
RAW = (bytes(12288), bytes([255]) * 12288)


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def hardware():
    plugged = None
    if sys.platform == "darwin":
        plugged = "AC Power" in output("pmset", "-g", "batt")
    return dict(
        logical_cpus=os.cpu_count(),
        address_bits=8 * np.dtype(np.intp).itemsize,
        ram_bytes=os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"),
        ac_power=plugged,
        model_bytes=182384,
    )


def qualified(host, hardware):
    return (
        host["arch"] in ("arm64", "aarch64")
        and hardware["address_bits"] == 64
        and hardware["logical_cpus"] == 16
        and hardware["ram_bytes"] == 48 << 30
        and hardware["ac_power"] is True
        and not hardware["dirty"]
    )


def inputs(root, model):
    path = resolve_output(root, model)
    (entry,) = [e for e in read_json(root / GOLDEN)["models"] if e["model"]["path"] == model]
    item = ref(path, model)
    exact(entry["model"], item, "model")
    exact(item["size"], 182384, "model_bytes")
    case = entry["cases"][1]
    exact(case["seed"], "0", "seed")
    exact(case["cem"], BUDGET, "budget")
    exact(asdict(load(path).header.cem), BUDGET, "header")
    if model == CONTROL:
        exact(item["sha256"], ORIGINAL[CONTROL], "control")
        exact(case["plan"]["hash"], BLACK_HASH[1], "control_plan")
    else:
        exact(item, read_registry(root)["file"], "registered")
    for key, name, raw in zip(("obs", "goal"), ("black", "white"), RAW, strict=True):
        image = f"fixtures/{name}.rgb"
        exact(case["input"][key], ref(resolve_output(root, image), image), "frame")
        exact([case["input"][key]["sha256"], case[key + "_sha256"]], [sha256_bytes(raw)] * 2, key)
    return case


def native(root, model):
    case = inputs(root, model)
    images = [np.frombuffer(b, np.uint8).reshape(64, 64, 3) for b in RAW]
    samples = []
    with NativeModel(load(root / model)) as runner:
        for i in range(-3, 20):
            start = time.perf_counter_ns()
            plan, env = runner.plan(*images, 0)
            elapsed = (time.perf_counter_ns() - start) / 1e6
            if i >= 0:
                samples.append(elapsed)
            check_plan(case, plan, env)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    require("torch" not in sys.modules, "training_import")
    return dict(
        samples_ms=samples,
        peak_bytes=peak if sys.platform == "darwin" else peak * 1024,
        runtime_sha256=sha256_file(library_path()),
    )


def summary(samples):
    require(isinstance(samples, list) and len(samples) == 20, "count")
    ordered = sorted(scalar(x, "duration", positive=True) for x in samples)
    return dict(
        p50_ms=(ordered[9] + ordered[10]) / 2,
        p95_ms=ordered[18],
        plans_per_second=20000 / sum(samples),
    )


def accepts(runtime, control, result):
    if control:
        return result["p95_ms"] <= (180 if runtime == "native" else 550)
    if runtime == "native":
        return (
            result["p95_ms"] <= 250
            and result["plans_per_second"] >= 4
            and result["peak_bytes"] <= 512 << 20
        )
    return (
        result["p95_ms"] <= 750
        and result["plans_per_second"] >= 1.33
        and result["peak_bytes"] <= 8 << 20
        and result["module_bytes"] <= 160 << 10
    )


def context(root, runtime):
    wasm = runtime == "wasm"
    binary = root / "web/jepa_pusht.wasm" if wasm else library_path()
    version = output("node", "--version") if wasm else platform.python_version()
    compiler = output("rustc", "-Vv").replace("\n", " ")
    flags = (
        "release --locked --target wasm32-unknown-unknown -C target-feature=+simd128 -C strip=symbols"
        if wasm
        else "release --locked"
    )
    return metadata(
        root,
        runtime,
        binary,
        describe_host("integer", 1, 1),
        f"{compiler} / {flags} / {version}",
        {**hardware(), "dirty": git_state(root)[1]},
    )


def metadata(root, runtime, binary, host, toolchain, extensions):
    return dict(
        schema=1,
        kind="timing",
        host=host,
        runtime=runtime,
        toolchain=toolchain,
        build=runtime_commit(root),
        runtime_sha256=sha256_file(binary),
        seed="0",
        cem=BUDGET,
        warmups=3,
        obs_sha256=sha256_bytes(RAW[0]),
        goal_sha256=sha256_bytes(RAW[1]),
        module_bytes=binary.stat().st_size,
        memory_scope="linear" if runtime == "wasm" else "rss",
        extensions=extensions,
    )


def combine(meta, row, case, model_sha):
    values = fields(row, "samples_ms peak_bytes runtime_sha256")
    exact(values["runtime_sha256"], meta["runtime_sha256"], "runtime")
    integer(values["peak_bytes"], "peak", 1, 2**63 - 1)
    return {
        **meta,
        **values,
        **summary(values["samples_ms"]),
        "model_sha256": model_sha,
        "plan_sha256": case["plan"]["hash"],
    }


def measure(root, runtime, model):
    command = (
        [sys.executable, "-m", "checks.bench", model]
        if runtime == "native"
        else ["node", str(root / "tests/bench.mjs"), model]
    )
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
    )
    return decode(subprocess.check_output(command, cwd=root / "python", env=env))


def series(root, directory, *, create):
    """Derive the attempt count from outcomes. Never discard an over-budget first run."""
    require(
        not any(os.getenv(k) for k in ("JEPA_NATIVE_LIB", "RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS")),
        "build",
    )
    validate_bundle(root / "web", root=root)
    meta = {runtime: context(root, runtime) for runtime in RUNTIMES}
    return _series(root, directory, meta, create=create)


def _series(root, directory, meta, *, create):
    models = MODELS if (root / GRAPH).is_file() else {"control": CONTROL}
    cases = {key: inputs(root, path) for key, path in models.items()}
    manifest = dict(schema=1, kind="benchmark", records=[], qualified=False, passed=False)
    entry = meta["native"]
    exact(entry["extensions"], meta["wasm"]["extensions"], "host")
    hardware_ok = qualified(entry["host"], entry["extensions"])
    for attempt in (1, 2):
        budgets = {"control": True, "model": GRAPH in models.values()}
        for name, model in models.items():
            for runtime in RUNTIMES:
                path = f"{attempt}/{name}-{runtime}.json"
                dest = resolve_output(directory, path)
                if create:
                    row = measure(root, runtime, model)
                else:
                    saved = read_json(dest)
                    row = {k: saved.get(k) for k in ("peak_bytes", "samples_ms", "runtime_sha256")}
                record = combine(meta[runtime], row, cases[name], sha256_file(root / model))
                if create:
                    write_json(dest, record, replace=False)
                    print(
                        path,
                        summary(record["samples_ms"]),
                        "peak",
                        record["peak_bytes"],
                        flush=True,
                    )
                exact(read_json(dest), record, "timing")
                manifest["records"].append(ref(dest, path))
                budgets[name] &= accepts(runtime, name == "control", record)
        manifest["qualified"] = hardware_ok and budgets["control"]
        manifest["passed"] = manifest["qualified"] and budgets["model"]
        if budgets["control"] and (len(models) == 1 or budgets["model"]):
            break
    path = resolve_output(directory, "summary.json")
    if create:
        write_json(path, manifest, replace=False)
    exact(read_json(path), manifest, "benchmark")
    names = {r["path"] for r in manifest["records"]} | {"summary.json"}
    exact(
        sorted(
            p.relative_to(directory).as_posix()
            for p in directory.rglob("*")
            if p.is_file() or p.is_symlink()
        ),
        sorted(names),
        "timing_files",
    )
    return manifest


def approved(root):
    directory = resolve_output(root, "docs/timings")
    decision = series(root, directory, create=False)
    return _receipt(root, directory, decision)


def audit_archived(root, library):
    """Check a reviewed host's samples against archived bytes without running foreign code."""
    directory = resolve_output(root, "docs/timings")
    meta = {}
    for runtime, binary in (("native", library), ("wasm", root / "web/jepa_pusht.wasm")):
        record = read_json(resolve_output(directory, f"1/control-{runtime}.json"))
        meta[runtime] = metadata(
            root, runtime, binary, record["host"], record["toolchain"], record["extensions"]
        )
    exact(meta["native"]["host"], meta["wasm"]["host"], "host")
    exact(meta["native"]["extensions"]["dirty"], False, "dirty")
    return _receipt(root, directory, _series(root, directory, meta, create=False))


def _receipt(root, directory, decision):
    require(decision["passed"], "budget", "E_GATE")
    receipt = read_json(resolve_output(root, "docs/timing-review.json"))
    exact(
        receipt,
        dict(
            schema=1,
            kind="timing_review",
            reviewed_by="@AbdelStark",
            summary=ref(directory / "summary.json", "docs/timings/summary.json"),
        ),
        "review",
    )
    return [
        ref(directory / item["path"], "docs/timings/" + item["path"])
        for item in decision["records"][-2:]
    ]


if __name__ == "__main__":
    root = resolve_root(Path.cwd())
    if sys.argv[1:]:
        require(len(sys.argv) == 2 and sys.argv[1] in MODELS.values(), "model")
        sys.stdout.buffer.write(encode(native(root, sys.argv[1])))
    else:
        dest = resolve_output(root, "build/bench/" + utc_now().replace(":", ""))
        print(dest.relative_to(root), flush=True)
        if git_state(root)[1]:
            print("Local changes. Treat measurements as diagnostic.", flush=True)
        result = series(root, dest, create=True)
        print("Control qualified", result["qualified"], "Candidate inside budget", result["passed"])
