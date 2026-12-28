from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from jepa_pusht.env import TinyPushT, rollout_closed_loop
from jepa_pusht.format import byte_accounting, load_jepa
from jepa_pusht.integer import IntegerPlanner
from jepa_pusht.metrics import summarize_success
from jepa_pusht.spec import EVAL_BUDGET, EVAL_SEED
from jepa_pusht.teacher import TeacherUnavailable, expected_teacher_bytes, teacher_weights_bytes


def evaluate_integer_model(
    model_path: str,
    *,
    episodes: int = 4,
    seed: int = EVAL_SEED,
    budget: int = EVAL_BUDGET,
    diagnostic: bool = True,
) -> dict[str, object]:
    model = load_jepa(model_path)
    planner = IntegerPlanner(model)
    outcomes = []
    details = []
    for episode in range(episodes):
        env = TinyPushT(seed=seed + episode)
        result = rollout_closed_loop(env, planner, budget=budget, seed=seed + episode)
        outcomes.append(1 if result["success"] else 0)
        details.append(result)
    summary = summarize_success(np.asarray(outcomes), seed=seed)
    accounting = byte_accounting(model)
    return {
        "model_path": model_path,
        "smoke": model.header.is_smoke,
        "diagnostic_env": "tiny-pusht" if diagnostic else "stable-worldmodel",
        "note": (
            "Diagnostic TinyPushT is not the official stable-worldmodel Push-T score. "
            "Official numbers require the GPU runbook."
        ),
        "metrics": summary,
        "bytes": accounting,
        "episodes": details,
        "pending_official_eval": True,
    }


def evaluate_teacher_baseline(
    weights_path: str | None,
    output_path: str,
) -> dict[str, object]:
    report: dict[str, object] = {
        "model": "quentinll/lewm-pusht",
        "published_success_rate": 0.96,
        "published_source": "stable-worldmodel docs/baselines.md and LeWM paper",
        "expected_weights_bytes": expected_teacher_bytes(),
        "status": "pending_gpu_run",
        "measured_success_rate": None,
        "measured_weights_bytes": None,
    }
    if weights_path and Path(weights_path).exists():
        report["measured_weights_bytes"] = teacher_weights_bytes(weights_path)
        report["status"] = "weights_present_eval_not_run"
    Path(output_path).write_text(json.dumps(report, indent=2) + "\n")
    return report


def try_official_eval() -> None:
    try:
        import stable_worldmodel  # noqa: F401
    except ImportError as exc:
        raise TeacherUnavailable(
            "stable-worldmodel is not installed; official Push-T eval is pending"
        ) from exc
