"""Lightweight Drift API (`drift-api` image, port 8002) consumed by the Read-Only MCP `get_drift_report` tool.

- ``GET  /healthz``
- ``GET  /v1/drift``      -> latest drift report (PSI / PR-AUC drop / prevalence ratio) + 8-group classification
- ``POST /v1/drift/psi``  -> compute Population Stability Index between reference & current samples

The latest report is seeded from ``DRIFT_REPORT_PATH`` (JSON written by the Databricks monitoring job
or a ConfigMap) when present; otherwise conservative healthy baselines are served. Read-only by design.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from velura_modelops.agents.degradation_matrix import classify_degradation

BASELINE_REPORT: dict[str, Any] = {
    "model_id": "velura_m01_card_fraud_xgb",
    "feature_psi": 0.06,
    "pr_auc_drop": 0.004,
    "prevalence_ratio": 1.0,
    "source": "baseline",
}
PSI_EPS = 1e-6


class PSIRequest(BaseModel):
    reference: list[float] = Field(min_length=10, max_length=200_000)
    current: list[float] = Field(min_length=10, max_length=200_000)
    bins: int = Field(10, ge=2, le=50)


def population_stability_index(reference: list[float], current: list[float], bins: int = 10) -> float:
    """PSI with quantile bins derived from the reference distribution (industry-standard definition)."""
    ref = sorted(float(x) for x in reference)
    cur = [float(x) for x in current]
    if any(math.isnan(x) for x in ref) or any(math.isnan(x) for x in cur):
        raise ValueError("NaN values are not allowed in PSI inputs")
    edges = sorted({ref[min(len(ref) - 1, int(len(ref) * q / bins))] for q in range(1, bins)})

    def _hist(values: list[float]) -> list[float]:
        counts = [0] * (len(edges) + 1)
        for v in values:
            idx = 0
            while idx < len(edges) and v > edges[idx]:
                idx += 1
            counts[idx] += 1
        total = float(len(values))
        return [max(c / total, PSI_EPS) for c in counts]

    p_ref, p_cur = _hist(ref), _hist(cur)
    return float(sum((c - r) * math.log(c / r) for r, c in zip(p_ref, p_cur, strict=True)))


def load_latest_report(path: str | None = None) -> dict[str, Any]:
    report_path = path or os.environ.get("DRIFT_REPORT_PATH")
    if report_path and Path(report_path).is_file():
        try:
            data = json.loads(Path(report_path).read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {**BASELINE_REPORT, **data, "source": str(report_path)}
        except (OSError, ValueError):
            pass
    return dict(BASELINE_REPORT)


def create_drift_api_app(report_path: str | None = None) -> FastAPI:
    app = FastAPI(title="VELURA Drift API (read-only)", version="1.0.0")

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok", "mode": "read-only"}

    @app.get("/v1/drift")
    def drift_report() -> dict[str, Any]:
        report = load_latest_report(report_path)
        diag = classify_degradation(report)
        return {**report, "classification": diag.primary_group, "severity": diag.severity}

    @app.post("/v1/drift/psi")
    def compute_psi(req: PSIRequest) -> dict[str, Any]:
        try:
            psi = population_stability_index(req.reference, req.current, req.bins)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        diag = classify_degradation({"feature_psi": psi})
        return {"feature_psi": round(psi, 6), "classification": diag.primary_group, "severity": diag.severity}

    return app
