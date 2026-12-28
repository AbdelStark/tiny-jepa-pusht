"""Read the same pinned graphs, images and malformed cases as the browser tests."""

from __future__ import annotations

import ctypes as ct
import hashlib
import struct
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np

from jepa_pusht import motion
from jepa_pusht.errors import StageError
from jepa_pusht.fixtures import (
    BLACK_HASH,
    CONTROL,
    GOLDEN,
    HIGH,
    NEGATIVE,
    ORIGINAL,
    SMOKE,
    frames,
    mutations,
    plan_record,
)
from jepa_pusht.format import load, parse
from jepa_pusht.integer import IntegerModel
from jepa_pusht.native import NativeModel, NativeSim, _load
from jepa_pusht.provenance import (
    decode,
    fields,
    read_json,
    resolve_output,
    resolve_root,
    seed_u64,
    sha256_bytes,
    verify_ref,
)
from jepa_pusht.records import exact
from jepa_pusht.registry import GRAPH


def reject(root: Path) -> int:
    spec = fields(read_json(root / NEGATIVE), "cases", kind="rejections")
    exact(spec, mutations((root / SMOKE).read_bytes()), "mutations")
    lib = _load()
    for case in spec["cases"]:
        raw = bytearray(resolve_output(root, case["model"]).read_bytes())
        if case["size"] is not None:
            raw = raw[: case["size"]].ljust(case["size"], b"\0")
        patch = bytes.fromhex(case["patch"])
        i = case["offset"]
        raw[i : i + len(patch)] = patch
        if case["rehash"]:
            raw[16:48] = hashlib.sha256(raw[:16] + raw[48:]).digest()
        try:
            parse(bytes(raw))
        except StageError as e:
            assert e.code == case["code"], (case["name"], e.code)
        else:
            raise AssertionError(f"accepted {case['name']}")
        ptr = lib.jepa_open(bytes(raw), len(raw))
        if ptr:
            lib.jepa_close(ptr)
            raise AssertionError(f"native accepted {case['name']}")
        error = ct.create_string_buffer(256)
        lib.jepa_last_error(error, len(error))
        assert error.value.decode().split()[0] == case["code"], (case["name"], error.value)
    return len(spec["cases"])


def match(field, expected, actual):
    if isinstance(expected, list | np.ndarray) or isinstance(actual, list | np.ndarray):
        a, b = np.asarray(expected), np.asarray(actual)
        if a.shape != b.shape:
            raise AssertionError(f"{field} shape {a.shape} vs {b.shape}")
        if a.dtype.kind not in "iu" or b.dtype.kind not in "iu":
            raise AssertionError(f"{field} non-integer")
        diff = np.flatnonzero(a != b)
        if diff.size:
            i = diff[0]
            raise AssertionError(f"{field}[{i}] expected {a.flat[i]} found {b.flat[i]}")
    elif type(expected) is not type(actual) or expected != actual:
        raise AssertionError(f"{field} expected {expected} found {actual}")


def check_plan(case, plan, env):
    d = plan_record(plan)
    expected = fields(case["plan"], "actions cost hash imagined goal")
    for field in d:
        match(field, expected[field], d[field])
    raw = struct.pack("<50h", *plan.actions)
    match("hash", expected["hash"], hashlib.sha256(raw).hexdigest())
    q = env.reshape(-1) * 65536
    if not np.array_equal(q, q.astype(np.int32)):
        raise AssertionError("environment coordinate outside Q16")
    match("env_q16", case["env_q16"], q.astype(np.int32))


def check_command(root, path, case, a, b):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "obs").write_bytes(a.tobytes())
        (work / "goal").write_bytes(b.tobytes())
        out = subprocess.run(
            [
                root / "rust/target/release/jepa-plan",
                "--model",
                path,
                "--obs",
                "obs",
                "--goal",
                "goal",
                "--seed",
                case["seed"],
                "--out",
                "out",
            ],
            cwd=work,
            check=True,
            capture_output=True,
        )
        record = fields(decode(out.stdout), "plan_sha256 cost plan_ms model_bytes actions")
        for key in ("cost", "actions"):
            match("cli." + key, case["plan"][key], record[key])
        match("cli.hash", case["plan"]["hash"], record["plan_sha256"])
        match("cli.bytes", path.stat().st_size, record["model_bytes"])
        assert record["plan_ms"] >= 0 and not out.stderr
        assert (work / "out").read_bytes() == struct.pack("<50h", *record["actions"])


def check(root: Path) -> None:
    models = fields(read_json(root / GOLDEN), "models", kind="golden")["models"]
    names = [SMOKE, CONTROL]
    names.extend(name for name in (GRAPH, motion.GRAPH) if (root / name).exists())
    names.extend(["fixtures/i4.jepa", "fixtures/i4_plain.jepa", "fixtures/i8_plain.jepa"])
    exact([entry["model"]["path"] for entry in models], names, "matrix")
    for path, sha in ORIGINAL.items():
        exact(sha256_bytes((root / path).read_bytes()), sha, "legacy")
    failures = []
    count = 0
    with NativeSim() as sim:
        for i, entry in enumerate(models):
            fields(entry, "model cases")
            item = entry["model"]
            path = resolve_output(root, item["path"])
            verify_ref(path, item)
            file = load(path)
            ref = IntegerModel(file)
            expected_seeds = (
                [str(HIGH)]
                if "i4" in path.name or "plain" in path.name
                else [str(HIGH), "0", "0", "1", "2"]
            )
            exact([r["seed"] for r in entry["cases"]], expected_seeds, "seeds")
            if i < 2:
                exact(entry["cases"][1]["plan"]["hash"], BLACK_HASH[i], "black")
            with NativeModel(file) as native:
                for case in entry["cases"]:
                    fields(case, "input seed cem plan env_q16 obs_sha256 goal_sha256")
                    try:
                        a, b = frames(root, sim, case["input"])
                        for key, frame in (("obs", a), ("goal", b)):
                            match(
                                case["input"]["kind"] + "." + key,
                                case[key + "_sha256"],
                                sha256_bytes(frame.tobytes()),
                            )
                        seed = seed_u64(case["seed"])
                        exact(case["cem"], asdict(file.header.cem), "cem")
                        first = ref.plan(a, b, seed)
                        check_plan(case, first, ref.to_env_action(first.actions))
                        actual, env = native.plan(a, b, seed)
                        check_plan(case, actual, env)
                        match("start", first.imagined[0], native.encode(a))
                        match(
                            "rollout",
                            first.imagined,
                            native.rollout(first.imagined[0], actual.actions),
                        )
                        check_command(root, path, case, a, b)
                        count += 1
                    except (AssertionError, StageError, subprocess.CalledProcessError) as error:
                        detail = (
                            f"E_PARITY {item['sha256']} {case['obs_sha256']} {case['goal_sha256']} "
                            f"seed {case['seed']} {case['cem']} {error}"
                        )
                        print(detail, file=sys.stderr)
                        failures.append(detail)
    bad = reject(root)
    if failures:
        raise AssertionError(f"{len(failures)} failures alongside {count} matching cases")
    print(
        f"Reference, native and CLI matched {count} plans. Both loaders rejected {bad} malformed graphs."
    )


if __name__ == "__main__":
    check(resolve_root(Path.cwd()))
