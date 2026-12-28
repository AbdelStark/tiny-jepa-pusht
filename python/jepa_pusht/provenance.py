"""Strict records, content identities and atomic publication shared by all stages."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path, PurePosixPath
from typing import Any, TypedDict, cast

from jepa_pusht import __version__
from jepa_pusht.errors import ExecutionError, Invalid, fail

PACKAGES = (
    "torch",
    "torchvision",
    "numpy",
    "transformers",
    "stable-worldmodel",
    "pymunk",
    "pygame",
    "opencv-python-headless",
    "imageio",
    "shapely",
    "matplotlib",
)
LOCKS = ("package-lock.json", "python/uv.lock", "rust/Cargo.lock")
HASH = re.compile(r"[0-9a-f]{64}")
COMMIT = re.compile(r"[0-9a-f]{40}")
STAGES = ("data", "label", "train", "export", "eval", "demo", "fixture", "report", "gate")
IDENTITY = (
    "stage",
    "commit",
    "dirty",
    "package",
    "python",
    "packages",
    "host",
    "locks",
    "settings",
    "inputs",
)


class Ref(TypedDict):
    path: str
    sha256: str
    size: int


class Host(TypedDict):
    os: str
    arch: str
    cpu: str
    threads: int
    workers: int
    device: str
    precision: str
    deterministic: bool


class Manifest(TypedDict):
    schema: int
    kind: str
    stage: str
    run_id: str
    created: str
    commit: str
    dirty: bool
    package: str
    python: str
    packages: dict[str, str]
    host: Host
    locks: list[Ref]
    settings: Ref
    inputs: list[Ref]
    outputs: list[Ref]


def resolve_root(cwd: Path) -> Path:
    path = cwd.resolve()
    for candidate in (path, *path.parents):
        if all(
            (candidate / marker).is_file()
            for marker in ("Makefile", "python/pyproject.toml", "rust/Cargo.toml")
        ):
            return candidate
    fail("E_CONFIG", "checkout")


def logical(path: str) -> str:
    if (
        not isinstance(path, str)
        or not path
        or path.startswith("/")
        or "\\" in path
        or any(c in path for c in (":", "\0", "?", "#"))
        or any(part in {"", ".", ".."} for part in path.split("/"))
        or any(ord(c) < 32 for c in path)
    ):
        fail("E_CONFIG", "path")
    return path


def resolve_output(root: Path, relative: str) -> Path:
    root = root.resolve()
    path = root.joinpath(*PurePosixPath(logical(relative)).parts)
    if not path.resolve().is_relative_to(root) or path.resolve() != path:
        fail("E_CONFIG", "path")
    if path.exists() and path.is_file() and path.stat().st_nlink > 1:
        fail("E_CONFIG", "alias")
    return path


def seed_u64(value: object) -> int:
    if (
        not isinstance(value, str)
        or not re.fullmatch(r"0|[1-9][0-9]{0,19}", value)
        or int(value) >= 2**64
    ):
        fail("E_SCHEMA", "seed")
    return int(value)


def valid_name(value: str) -> str:
    if (
        not isinstance(value, str)
        or not re.fullmatch(r"[a-z][a-z0-9_]{0,47}", value)
        or value in {"teacher", "gate"}
    ):
        fail("E_CONFIG", "name")
    return value


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path) -> str:
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def ref(path: Path, name: str) -> Ref:
    if path.is_symlink() or not path.is_file():
        fail("E_INTEGRITY", "file")
    return Ref(path=logical(name), size=path.stat().st_size, sha256=sha256_file(path))


def byte_ref(raw: bytes, name: str) -> Ref:
    return Ref(path=logical(name), size=len(raw), sha256=sha256_bytes(raw))


def _pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, element in items:
        if key in value:
            fail("E_SCHEMA", "duplicate")
        value[key] = element
    return value


def _float(value: str) -> float:
    x = float(value)
    if not math.isfinite(x):
        fail("E_SCHEMA", "finite")
    return x


def decode(raw: bytes) -> Any:
    try:
        return json.loads(
            raw.decode("utf-8"), object_pairs_hook=_pairs, parse_constant=_float, parse_float=_float
        )
    except (ValueError, RecursionError, UnicodeError) as error:
        raise Invalid("E_SCHEMA", "json") from error


def encode(value: object) -> bytes:
    try:
        return (
            json.dumps(
                value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            ).encode()
            + b"\n"
        )
    except (ValueError, OverflowError, TypeError, RecursionError) as error:
        raise Invalid("E_SCHEMA", "json") from error


def digest(value: object) -> str:
    """Logical identity is only defined on integers, strings, bools, nulls and collections."""

    def check(v: object) -> None:
        if type(v) in (str, int, bool, type(None)):
            return
        if isinstance(v, dict) and all(type(k) is str for k in v):
            for x in v.values():
                check(x)
        elif isinstance(v, list):
            for x in v:
                check(x)
        else:
            fail("E_SCHEMA", "logical_hash")

    check(value)
    return sha256_bytes(encode(value)[:-1])


def fields(obj: Any, keys: str, *, kind: str | None = None) -> dict[str, Any]:
    expected = set(keys.split())
    if not isinstance(obj, dict):
        fail("E_SCHEMA", "object")
    if kind is not None:
        expected.update(("schema", "kind"))
        if type(obj.get("schema")) is not int or obj.get("schema") != 1 or obj.get("kind") != kind:
            fail("E_SCHEMA", kind)
        if "extensions" in obj:
            ext = obj["extensions"]
            if not isinstance(ext, dict) or any(
                type(x) not in (int, float, str, bool, type(None)) for x in ext.values()
            ):
                fail("E_SCHEMA", "extensions")
            expected.add("extensions")
    if expected != set(obj):
        fail("E_SCHEMA", kind or "fields")
    return obj


def read_json(path: Path, *, limit: int = 8 << 20) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        fail("E_IO", "record")
    with path.open("rb") as fp:
        raw = fp.read(limit + 1)
    if len(raw) > limit:
        fail("E_LIMIT", "record")
    value = decode(raw)
    if not isinstance(value, dict):
        fail("E_SCHEMA", "record")
    return value


def checked_ref(value: Any) -> Ref:
    fields(value, "path size sha256")
    logical(value["path"])
    if (
        not isinstance(value["sha256"], str)
        or not HASH.fullmatch(value["sha256"])
        or type(value["size"]) is not int
        or not 0 <= value["size"] < 2**64
    ):
        fail("E_SCHEMA", "ref")
    return cast(Ref, value)


def verify_ref(path: Path, expected: Ref) -> None:
    checked_ref(expected)
    if (
        path.is_symlink()
        or not path.is_file()
        or path.stat().st_size != expected["size"]
        or sha256_file(path) != expected["sha256"]
    ):
        fail("E_INTEGRITY", "file")


def sync_dir(path: Path) -> None:
    # Directory fsync is unavailable on some filesystems.
    if os.name == "posix":
        import errno

        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        except OSError as exc:
            if exc.errno not in (errno.EINVAL, errno.ENOTSUP):
                raise
        finally:
            os.close(fd)


@contextmanager
def reservation(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_name(f".{path.name}.lock")
    try:
        file = lock.open("x")
    except FileExistsError as exc:
        raise ExecutionError("E_BUSY", "lock") from exc
    try:
        with file:
            file.write(f"{os.getpid()}\n")
        yield
    finally:
        if sys.exc_info()[0] is None:
            lock.unlink()
        else:
            with suppress(OSError):
                lock.unlink()


@contextmanager
def sibling(path: Path) -> Iterator[Path]:
    """On success publish exactly the bytes fsynced in the same directory."""
    if path.is_symlink() or (path.is_file() and path.stat().st_nlink > 1):
        fail("E_CONFIG", "symlink")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".part", dir=path.parent)
    os.close(fd)
    partial = Path(tmp)
    try:
        yield partial
        with partial.open("rb") as fp:
            os.fsync(fp.fileno())
        os.replace(partial, path)
        sync_dir(path.parent)
    finally:
        with suppress(OSError):
            partial.unlink()


def write_bytes(path: Path, raw: bytes, *, replace: bool = True) -> None:
    with reservation(path):
        if path.exists() and not replace:
            if path.is_symlink() or path.stat().st_size != len(raw) or path.read_bytes() != raw:
                fail("E_BUSY", "destination")
            return
        with sibling(path) as tmp:
            tmp.write_bytes(raw)


def write_json(
    path: Path, value: Mapping[str, Any], *, name: str | None = None, replace: bool = True
) -> Ref:
    if (
        type(value.get("schema")) is not int
        or value.get("schema") != 1
        or not isinstance(value.get("kind"), str)
    ):
        fail("E_SCHEMA", "record")
    raw = encode(value)
    result = byte_ref(raw, name or path.name)
    write_bytes(path, raw, replace=replace)
    return result


@contextmanager
def new_directory(path: Path) -> Iterator[Path]:
    with reservation(path):
        if path.exists() or path.is_symlink():
            fail("E_BUSY", "directory")
        tmp = Path(tempfile.mkdtemp(prefix=f".{path.name}.", dir=path.parent))
        try:
            yield tmp
            os.rename(tmp, path)
            sync_dir(path.parent)
        finally:
            if tmp.exists():
                shutil.rmtree(tmp, ignore_errors=True)


def git_state(root: Path) -> tuple[str, bool]:
    def run(*args: str) -> str:
        p = subprocess.run(
            ["git", "-C", str(root), *args], capture_output=True, text=True, check=True
        )
        return p.stdout.strip()

    try:
        commit = run("rev-parse", "HEAD")
        dirty = bool(run("status", "--porcelain"))
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ExecutionError("E_DEPENDENCY", "git") from exc
    if not COMMIT.fullmatch(commit):
        fail("E_DEPENDENCY", "revision")
    return commit, dirty


def cpu_model() -> str:
    if sys.platform == "darwin":
        return subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    if Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor() or platform.machine()


def describe_host(precision: str, threads: int, workers: int, deterministic: bool = True) -> Host:
    return Host(
        os=platform.system() + " " + platform.release(),
        arch=platform.machine(),
        cpu=cpu_model(),
        threads=threads,
        workers=workers,
        device="cpu",
        precision=precision,
        deterministic=deterministic,
    )


def manifest(
    stage: str, settings: Ref, inputs: list[Ref], host: Host, *, root: Path | None = None
) -> Manifest:
    root = root or resolve_root(Path.cwd())
    commit, dirty = git_state(root)
    identity: dict[str, Any] = {
        "stage": stage,
        "commit": commit,
        "dirty": dirty,
        "package": __version__,
        "python": platform.python_version(),
        "packages": {name: version(name) for name in PACKAGES},
        "host": host,
        "locks": [ref(root / p, p) for p in LOCKS],
        "settings": settings,
        "inputs": sorted(inputs, key=lambda x: x["path"]),
    }
    result = identity | {
        "schema": 1,
        "kind": "run",
        "created": utc_now(),
        "run_id": digest(identity),
        "outputs": [],
    }
    return validate_manifest(result)


def validate_manifest(value: Any) -> Manifest:
    data = fields(value, " ".join(IDENTITY) + " created run_id outputs", kind="run")
    if (
        data["stage"] not in STAGES
        or not isinstance(data["commit"], str)
        or not COMMIT.fullmatch(data["commit"])
        or type(data["dirty"]) is not bool
        or not all(isinstance(data[k], str) and data[k] for k in ("package", "python", "created"))
        or not isinstance(data["packages"], dict)
        or not set(PACKAGES) <= data["packages"].keys()
        or not all(isinstance(v, str) and v for v in data["packages"].values())
    ):
        fail("E_SCHEMA", "run")
    try:
        parsed = datetime.strptime(data["created"], "%Y-%m-%dT%H:%M:%SZ")
        if parsed.strftime("%Y-%m-%dT%H:%M:%SZ") != data["created"]:
            fail("E_SCHEMA", "created")
    except ValueError as exc:
        raise Invalid("E_SCHEMA", "created") from exc
    checked_ref(data["settings"])
    for key in ("locks", "inputs", "outputs"):
        if not isinstance(data[key], list):
            fail("E_SCHEMA", key)
        paths = [checked_ref(x)["path"] for x in data[key]]
        if paths != sorted(set(paths)) or (key == "locks" and paths != list(LOCKS)):
            fail("E_SCHEMA", key)
    host = fields(data["host"], "os arch cpu threads workers device precision deterministic")
    if (
        host["device"] != "cpu"
        or host["precision"] not in ("f32", "bf16", "integer")
        or type(host["deterministic"]) is not bool
        or not all(type(host[k]) is int and 0 < host[k] < 65536 for k in ("threads", "workers"))
        or not all(isinstance(host[k], str) and host[k] for k in ("os", "arch", "cpu"))
    ):
        fail("E_SCHEMA", "host")
    if data["run_id"] != digest({k: data[k] for k in IDENTITY}):
        fail("E_INTEGRITY", "run_id")
    return cast(Manifest, data)


def preflight(root: Path) -> None:
    root.mkdir(exist_ok=True, parents=True)
    if shutil.disk_usage(root).free < 8 << 30:
        fail("E_LIMIT", "scratch")
    if os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") < 16 << 30:
        fail("E_LIMIT", "ram")
