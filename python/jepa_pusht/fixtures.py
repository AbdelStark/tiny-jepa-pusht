"""Explicit, offline reference generation. Normal checks never write expectations."""

from __future__ import annotations

import argparse
import struct
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np

from jepa_pusht import motion
from jepa_pusht.format import (
    FLAG_INT4,
    FLAG_PROPOSAL,
    I4,
    I8,
    JepaFile,
    Tensor,
    load,
    parse,
    serialize,
)
from jepa_pusht.integer import IntegerModel, Plan
from jepa_pusht.native import NativeSim
from jepa_pusht.pipeline import Stage, progress
from jepa_pusht.provenance import (
    Ref,
    byte_ref,
    describe_host,
    fields,
    read_json,
    ref,
    reservation,
    resolve_output,
    seed_u64,
    sha256_bytes,
    verify_ref,
    write_bytes,
    write_json,
)
from jepa_pusht.records import exact
from jepa_pusht.registry import GRAPH, read_registry

SMOKE = "fixtures/random.jepa"
CONTROL = "fixtures/control.jepa"
POSES = "fixtures/poses.json"
GOLDEN = "fixtures/golden.json"
NEGATIVE = "fixtures/rejections.json"
HIGH = 2**63 + 5
ORIGINAL = {
    SMOKE: "5a829366ebffebed6eab01b47fc7a4cc0c8511173eb29f63dae1cb474beac08b",
    CONTROL: "4984bbdf4b42c5907dd1e89ccfc99d3ebdbf761e24b6cab594e180da06aedf31",
    POSES: "9794439976f317578456c3c71336a75577c6cf64e559e3feb8f76494b60d9df2",
}
BLACK_HASH = (
    "6a266c3fa366316777b353c8d5dc45de2d500535c065c5f1aa72a6f2b093d717",
    "cfd3c6fcda440b6786d98b1b35fea0f44acbdbac492dd8aa3ddeca55ed00f830",
)


def matrix(file: JepaFile, *, packed: bool, proposal: bool) -> bytes:
    """Derive small format controls entirely in integers. An odd first width tests padding."""
    flags = file.header.flags
    if not proposal:
        flags &= ~FLAG_PROPOSAL
    if packed:
        flags |= FLAG_INT4
    tensors = {}
    for name, tensor in file.tensors.items():
        if not proposal and name.startswith("prop."):
            continue
        data = tensor.data
        if name.startswith("enc.conv0.") and not name.endswith(".shift"):
            data = data[:-1]
        if name == "enc.conv1.w":
            data = data[:, :-1]
        kind = tensor.dtype
        if packed and kind == I8:
            kind = I4
            data = np.clip(data, -7, 7).astype(np.int8)
        tensors[name] = Tensor(kind, data)
    return serialize(replace(file.header, flags=flags), tensors)


def mutations(smoke: bytes) -> dict[str, Any]:
    rows = []

    def case(
        name: str,
        offset: int,
        patch: bytes,
        *,
        path: str = SMOKE,
        size: int | None = None,
        code: str = "E_FORMAT",
        rehash: bool = True,
    ) -> None:
        rows.append(
            dict(
                name=name,
                model=path,
                offset=offset,
                patch=patch.hex(),
                size=size,
                rehash=rehash,
                code=code,
            )
        )

    for size in (0, 1, 16, 47, 127, 128, 191, 2815, 2816, len(smoke) - 1):
        case(f"truncate-{size}", 0, b"", size=size, rehash=False)
    case("oversize", 0, b"", size=(2 << 20) + 1, code="E_LIMIT", rehash=False)
    case("digest", 16, bytes([smoke[16] ^ 1]), code="E_INTEGRITY", rehash=False)
    for name, offset, value in (
        ("magic", 0, b"0"),
        ("version", 4, b"\x01"),
        ("flags", 6, b"\xff"),
        ("header", 8, b"\0"),
        ("payload-size", 12, b"\xff" * 4),
        ("reserved", 96, b"\xff"),
        ("count", 72, b"\x00"),
        ("width", 50, b"\xff"),
        ("elites", 60, b"\x01"),
        ("steps", 62, b"\x41"),
        ("budget", 58, struct.pack("<HHH", 1024, 30, 30)),
        ("scale", 88, b"\x00" * 4),
        ("scaler-overflow", 80, struct.pack("<i", 2**31 - 1)),
        ("name", 128, b"x" * 24),
        ("duplicate", 192, smoke[128:152]),
        ("padding", 128 + 42, b"\x01"),
        ("rank", 128 + 24, b"\x05"),
        ("dtype", 128 + 25, b"\x04"),
        ("shape", 128 + 26, struct.pack("<HHHH", 8, 3, 9, 1)),
        ("product", 128 + 26, b"\xff" * 8),
        ("overlap", 192 + 34, b"\0" * 4),
        ("hole", 128 + 34, b"\x01"),
        ("offset-overflow", 128 + 34, b"\xff" * 4),
        ("size", 128 + 38, b"\xff" * 4),
        ("int8-range", 2816, b"\x80"),
        ("multiplier", 2816 + 216 + 32, b"\0" * 4),
        ("shift", 2816 + 216 + 64, b"\x3f"),
    ):
        case(name, offset, value)
    case("odd-tail", 2816 + 94, b"\x10", path="fixtures/i4.jepa")
    case("int4-range", 2816, b"\x08", path="fixtures/i4.jepa")
    return {"schema": 1, "kind": "rejections", "cases": rows}


def frames(root: Path, sim: NativeSim, src: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    def image(key: str) -> np.ndarray:
        if src["kind"] == "pose":
            return sim.render(np.asarray(src[key], np.float64), 64)
        item = src[key]
        path = resolve_output(root, item["path"])
        verify_ref(path, item)
        exact(item["size"], 12288, "frame")
        return np.frombuffer(path.read_bytes(), dtype=np.uint8).reshape(64, 64, 3)

    if src["kind"] == "pose":
        fields(src, "kind start goal")
        return image("start"), image("goal")
    exact(src["kind"], "rgb", "frame")
    fields(src, "kind obs goal")
    return image("obs"), image("goal")


def plan_record(plan: Plan) -> dict[str, Any]:
    return dict(
        actions=plan.actions.tolist(),
        cost=plan.cost,
        hash=plan.hash,
        imagined=plan.imagined.tolist(),
        goal=plan.goal.tolist(),
    )


def generate(root: Path, models: list[Ref]) -> list[Ref]:
    poses = fields(read_json(root / POSES), "rows", kind="poses")["rows"]
    smoke = load(root / SMOKE)
    assets: list[Ref] = []

    def asset(name: str, raw: bytes) -> Ref:
        path = "fixtures/" + name
        write_bytes(resolve_output(root, path), raw, replace=False)
        item = byte_ref(raw, path)
        assets.append(item)
        return item

    pattern = bytes((17 * i + 31 * (i // 192) + i // 7) % 256 for i in range(12288))
    black = asset("black.rgb", bytes(12288))
    white = asset("white.rgb", b"\xff" * 12288)
    texture = asset("texture.rgb", pattern)
    alternatives = [
        asset(name, matrix(smoke, packed=packed, proposal=proposal))
        for name, packed, proposal in (
            ("i4.jepa", True, True),
            ("i4_plain.jepa", True, False),
            ("i8_plain.jepa", False, False),
        )
    ]
    golden = []
    with NativeSim() as sim:
        for i, item in enumerate([*models, *alternatives]):
            raw = resolve_output(root, item["path"]).read_bytes()
            exact(byte_ref(raw, item["path"]), item, "model")
            file = parse(raw)
            reference = IntegerModel(file)
            inputs = [(dict(kind="rgb", obs=texture, goal=black), HIGH)]
            if i < len(models):
                inputs += [(dict(kind="rgb", obs=black, goal=white), 0)]
                inputs += [
                    (dict(kind="pose", start=p["start"], goal=p["goal"]), seed_u64(p["seed"]))
                    for p in poses
                ]
            cases = []
            for src, seed in inputs:
                a, b = frames(root, sim, src)
                plan = reference.plan(a, b, seed)
                if i < 2 and src["kind"] == "pose":
                    exact(plan.hash, poses[seed]["hashes"][i], "legacy")
                if i < 2 and src["kind"] == "rgb" and seed == 0:
                    exact(plan.hash, BLACK_HASH[i], "black")
                env = (reference.to_env_action(plan.actions) * 65536).astype(np.int32)
                cases.append(
                    dict(
                        input=src,
                        seed=str(seed),
                        cem=asdict(file.header.cem),
                        plan=plan_record(plan),
                        env_q16=env.reshape(-1).tolist(),
                        obs_sha256=sha256_bytes(a.tobytes()),
                        goal_sha256=sha256_bytes(b.tobytes()),
                    )
                )
            golden.append(dict(model=item, cases=cases))
            progress("check", i + 1, len(models) + len(alternatives), "verified reference inputs")
    assets.append(write_json(resolve_output(root, NEGATIVE), mutations(smoke.raw), name=NEGATIVE))
    assets.append(
        write_json(
            resolve_output(root, GOLDEN), dict(schema=1, kind="golden", models=golden), name=GOLDEN
        )
    )
    return assets


def run_stage(args: argparse.Namespace, stage: Stage) -> list[Ref]:
    inputs = []
    for path, sha in ORIGINAL.items():
        item = ref(resolve_output(stage.root, path), path)
        exact(item["sha256"], sha, "legacy")
        inputs.append(item)
    models = inputs[:2]
    for graph, reader in ((GRAPH, read_registry), (motion.GRAPH, motion.read_registry)):
        if (stage.root / graph).exists():
            reader(stage.root)
            candidate = ref(resolve_output(stage.root, graph), graph)
            models.append(candidate)
            inputs.append(candidate)
    stage.begin(
        {"author": "integer", "models": models, "high_seed": str(HIGH)},
        inputs,
        describe_host("integer", 1, 1),
    )
    with reservation(stage.root / "fixtures"):
        return generate(stage.root, models)
