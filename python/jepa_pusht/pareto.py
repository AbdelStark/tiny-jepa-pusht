from __future__ import annotations

import json
from pathlib import Path

from jepa_pusht.eval import evaluate_integer_model
from jepa_pusht.format import load_jepa
from jepa_pusht.spec import LEWM_WEIGHTS_BYTES


SWEEP = (
    {"latent_dim": 16, "bits": 8, "proposal": True},
    {"latent_dim": 32, "bits": 8, "proposal": True},
    {"latent_dim": 64, "bits": 8, "proposal": True},
    {"latent_dim": 32, "bits": 4, "proposal": True},
    {"latent_dim": 32, "bits": 8, "proposal": False},
)


def pareto_table(model_paths: list[str], output_path: str, episodes: int = 2) -> dict[str, object]:
    rows = []
    for path in model_paths:
        model = load_jepa(path)
        eval_report = evaluate_integer_model(path, episodes=episodes)
        rows.append(
            {
                "path": path,
                "latent_dim": model.header.latent_dim,
                "int4": model.header.is_int4,
                "proposal": model.header.has_proposal,
                "smoke": model.header.is_smoke,
                "deployed_bytes": len(model.raw),
                "compression_vs_lewm": LEWM_WEIGHTS_BYTES / max(len(model.raw), 1),
                "diagnostic_success_rate": eval_report["metrics"]["success_rate"],
                "official_success_rate": None,
                "status": "pending_gpu_run" if not model.header.is_smoke else "smoke_fixture",
            }
        )
    payload = {
        "baseline_lewm_bytes": LEWM_WEIGHTS_BYTES,
        "baseline_lewm_published_success": 0.96,
        "rows": rows,
        "note": "Official distilled success rates stay null until the GPU sweep finishes.",
    }
    Path(output_path).write_text(json.dumps(payload, indent=2) + "\n")
    return payload
