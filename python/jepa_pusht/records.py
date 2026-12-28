"""Strict readers for small, replayable training and scale evidence. No training runtime."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, TypedDict, cast

import numpy as np

from jepa_pusht.errors import fail
from jepa_pusht.fixedpoint import fixed_multipliers
from jepa_pusht.format import JepaFile
from jepa_pusht.provenance import (
    HASH,
    Manifest,
    Ref,
    checked_ref,
    decode,
    encode,
    fields,
    read_json,
    resolve_output,
    verify_ref,
)
from jepa_pusht.spec import ACT_MAX, ACTION_ONE, PIXEL_SCALE, rate

MODEL = "z96_int8"
PROTOCOL = "pusht-rendered-v1"
BUDGET = {"samples": 300, "elites": 30, "iters": 30, "init_std": 8192, "min_std": 1}
STUDENT = {"latent_dim": 96, "channels": [16, 32, 48, 32], "pred_hidden": 192, "prop_hidden": 64}
RECIPE = {
    "name": MODEL,
    "bits": 8,
    "target": "teacher",
    "student": STUDENT,
    "steps": 16000,
    "qat_steps": 1500,
    "batch_windows": 64,
    "extra_frames": 256,
    "lr": 0.002,
    "qat_lr": 0.0002,
    "weight_decay": 0.0001,
    "seed": 0,
    "init_from": None,
}
TRAIN_COUNTS = {
    "train_frames": 216028,
    "dev_frames": 14517,
    "train_windows": 172428,
    "dev_windows": 12037,
}
CALIBRATION_PAIRS = "3bffab88bae5a71345392f7190d67c60346020f61ff24e82d475329db1866f5d"
LABEL_PLAN = "ea2b0429e6b3bd60652fa8ff2edc5a1d50d97106a6ed0f2bdecc62fe4cc47fc0"
DEMO_DIGESTS = {
    "dev": "ac27dde2dbb1bd8c92eaa4a201724199aa616b794de08eace90863b3ef97c538",
    "official": "f271271a270627009c922c29b93fb4618e8622430123ff8e7734110ed11b2f3e",
    "test": "e3ed422057a7bd50251ed88bd5203fa72db8e0765dc2ade69d63c3835d9be3e1",
}
HEADROOM = 1.25


class Validation(TypedDict):
    windows: int
    enc: float
    dyn_1: float
    dyn_3: float
    dyn_5: float
    copy_5: float
    prop: float | None


def require(condition: bool, field: str, code: str = "E_SCHEMA") -> None:
    if not condition:
        fail(code, field)


def exact(value: object, expected: object, field: str) -> None:
    """Compare schema values without treating bools as integers."""
    require(encode(value) == encode(expected), field, "E_INTEGRITY")


def integer(value: Any, field: str, lo: int = 0, hi: int = 2**32 - 1) -> int:
    if type(value) is not int or not lo <= value <= hi:
        fail("E_SCHEMA", field)
    return value


def scalar(value: Any, field: str, *, positive: bool = False) -> float:
    if (
        type(value) is not float
        or not math.isfinite(value)
        or value < 0
        or (positive and value == 0)
    ):
        fail("E_SCHEMA", field)
    return value


def hashed(value: Any, field: str) -> str:
    if not isinstance(value, str) or not HASH.fullmatch(value):
        fail("E_SCHEMA", field)
    return value


def lookup(refs: list[Ref], name: str) -> Ref:
    selected = [r for r in refs if r["path"] == name]
    if len(selected) != 1:
        fail("E_INTEGRITY", "parent")
    return checked_ref(selected[0])


def work_path(work: Path, parent: Ref) -> Path:
    if not checked_ref(parent)["path"].startswith("work/"):
        fail("E_SCHEMA", "private_path")
    return resolve_output(work, parent["path"][5:])


def run_settings(path: Path, run: Manifest) -> dict[str, Any]:
    verify_ref(path, run["settings"])
    settings = fields(read_json(path), "stage values", kind="settings")
    if settings["stage"] != run["stage"] or not isinstance(settings["values"], dict):
        fail("E_SCHEMA", "settings")
    return cast(dict[str, Any], settings["values"])


def validation(value: Any, windows: int, proposal: bool) -> Validation:
    obj = fields(value, "windows enc dyn_1 dyn_3 dyn_5 copy_5 prop")
    exact(obj["windows"], windows, "windows")
    for key in ("enc", "dyn_1", "dyn_3", "dyn_5", "copy_5", "prop"):
        if key == "prop" and not proposal:
            require(obj[key] is None, key)
        else:
            scalar(obj[key], key)
    return cast(Validation, obj)


def read_metrics(path: Path, run: Manifest, settings: dict[str, Any]) -> Validation:
    cfg = settings["config"]
    require(isinstance(cfg, dict) and cfg["target"] == "teacher", "target")
    proposal = cfg["student"]["prop_hidden"] > 0
    count = integer(settings["dev_windows"], "dev_windows", 1)
    windows = len(range(0, count, max(1, count // 1500)))
    log = integer(settings["log_every"], "log_every", 1)
    every = integer(settings["eval_every"], "eval_every", 1)
    result = None
    with path.open("rb") as rows:
        for phase, steps, base in (
            ("float", 0 if cfg["init_from"] else cfg["steps"], cfg["lr"]),
            ("qat", cfg["qat_steps"], cfg["qat_lr"]),
        ):
            step = 0
            elapsed = 0.0
            while step < steps:
                following = min(steps, (step // log + 1) * log, (step // every + 1) * every)
                raw = rows.readline(16385)
                require(len(raw) <= 16384 and raw.endswith(b"\n"), "metric")
                row = fields(
                    decode(raw),
                    "run_id phase step sec count enc dyn prop grad_norm lr dev",
                    kind="metric",
                )
                require(raw == encode(row), "metric_encoding")
                exact(
                    [row["run_id"], row["phase"], row["step"], row["count"]],
                    [run["run_id"], phase, following, following - step],
                    "interval",
                )
                step = following
                sec = scalar(row["sec"], "sec")
                require(sec >= elapsed, "clock")
                elapsed = sec
                require(
                    math.isclose(
                        scalar(row["lr"], "lr"),
                        rate(base, step - 1, steps),
                        rel_tol=1e-12,
                        abs_tol=1e-18,
                    ),
                    "lr",
                )
                for key in ("enc", "dyn", "grad_norm", "prop"):
                    if key == "prop" and not proposal:
                        require(row[key] is None, key)
                    else:
                        scalar(row[key], key)
                if step == steps or step % every == 0:
                    result = validation(row["dev"], windows, proposal)
                else:
                    require(row["dev"] is None, "unscheduled")
        require(not rows.read(1), "trailing_metrics")
    if result is None:
        fail("E_SCHEMA", "metrics")
    return result


def check_scales(scales: Any, file: JepaFile, shards: list[Ref], *, canonical: bool) -> None:
    s = fields(
        scales,
        "windows pairs_sha256 shards noise_seed headroom latent_scale mean std layers",
        kind="scales",
    )
    n = integer(s["windows"], "windows", 1, 2048)
    hashed(s["pairs_sha256"], "calibration")
    if canonical:
        exact([n, s["pairs_sha256"]], [2048, CALIBRATION_PAIRS], "calibration")
    exact([s["shards"], s["headroom"], s["noise_seed"]], [shards, HEADROOM, 0], "calibration")
    for key, expected in (
        ("mean", file.header.action_mean_q16),
        ("std", file.header.action_std_q16),
    ):
        pair = s[key]
        require(
            isinstance(pair, list)
            and len(pair) == 2
            and all(type(v) is float and math.isfinite(v) and abs(v) <= 32768 for v in pair),
            key,
        )
        require(tuple(round(v * 65536) for v in pair) == expected, "scaler", "E_INTEGRITY")
    latent = scalar(s["latent_scale"], "latent_scale", positive=True)
    names = [k[:-2] for k in file.tensors if k.endswith(".w")]
    layers = fields(s["layers"], " ".join(names + ["pred.act", "pred.add"]))
    action = 1.0 / ACTION_ONE
    previous = PIXEL_SCALE
    for name in names + ["pred.act", "pred.add"]:
        layer = fields(layers[name], "peak input output weight clipped values")
        peak = scalar(layer["peak"], "peak", positive=True)
        s_in = scalar(layer["input"], "input", positive=True)
        s_out = scalar(layer["output"], "output", positive=True)
        require(peak >= 1e-6, "peak")
        expected_in = {
            "pred.fc0": latent,
            "prop.fc0": latent,
            "pred.act": action,
            "pred.add": latent,
        }.get(name, previous)
        expected_out = {
            "enc.fc": latent,
            "pred.fc2": latent,
            "pred.add": latent,
            "pred.act": latent,
            "prop.fc1": action,
        }.get(name, peak * HEADROOM / ACT_MAX)
        exact([s_in, s_out], [expected_in, expected_out], "domain")
        previous = s_out
        conversion = name in ("pred.act", "pred.add")
        width = 0 if conversion else file[name + ".w"].shape[0]
        weights = layer["weight"]
        require(isinstance(weights, list) and len(weights) == width, "weight")
        for weight in weights:
            scalar(weight, "weight", positive=True)
        if name != "pred.add":
            ratios = np.asarray(weights or [1.0], dtype=np.float64) * s_in / s_out
            mult, shift = fixed_multipliers(ratios)
            require(
                bool(np.array_equal(mult, file[name + ".mult"]))
                and shift == int(file[name + ".shift"][0]),
                "requantization",
                "E_INTEGRITY",
            )
        width = {"pred.act": 10, "pred.add": file.header.latent_dim}.get(name, width)
        values = n * width
        if name.startswith("enc.conv"):
            values *= (32 >> int(name[-1])) ** 2
        if name.startswith("pred."):
            values *= 15
        exact(layer["values"], values, "denominator")
        integer(layer["clipped"], "clipped", 0, values)
    maximum = max(
        *(layers[k]["peak"] for k in ("enc.fc", "pred.fc2", "pred.add")),
        ACT_MAX / ACTION_ONE / HEADROOM,
    )
    exact(latent, maximum * HEADROOM / ACT_MAX, "latent_scale")
