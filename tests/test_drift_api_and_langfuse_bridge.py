"""Drift API (drift-api image) and Langfuse Bridge (langfuse-bridge image) service contracts."""

from __future__ import annotations

import json
import random

from fastapi.testclient import TestClient

from velura_modelops.agents.drift_api import create_drift_api_app, population_stability_index
from velura_modelops.agents.langfuse_bridge import LangfuseForwarder, create_langfuse_bridge_app


def test_psi_detects_shift_and_stays_low_for_same_distribution() -> None:
    rng = random.Random(7)
    ref = [rng.gauss(0.0, 1.0) for _ in range(5000)]
    same = [rng.gauss(0.0, 1.0) for _ in range(5000)]
    shifted = [rng.gauss(1.5, 1.0) for _ in range(5000)]
    assert population_stability_index(ref, same) < 0.05
    assert population_stability_index(ref, shifted) > 0.25


def test_drift_api_endpoints(tmp_path) -> None:
    client = TestClient(create_drift_api_app())
    assert client.get("/healthz").json()["status"] == "ok"
    report = client.get("/v1/drift").json()
    assert report["source"] == "baseline" and "classification" in report

    custom = tmp_path / "drift.json"
    custom.write_text(json.dumps({"feature_psi": 0.4}), encoding="utf-8")
    drifted = TestClient(create_drift_api_app(report_path=str(custom))).get("/v1/drift").json()
    assert drifted["classification"] == "DATA_DRIFT_COVARIATE"

    rng = random.Random(1)
    resp = client.post(
        "/v1/drift/psi",
        json={"reference": [rng.random() for _ in range(500)], "current": [rng.random() + 1 for _ in range(500)]},
    )
    assert resp.status_code == 200 and resp.json()["classification"] == "DATA_DRIFT_COVARIATE"


def test_langfuse_bridge_re_redacts_and_buffers_without_forwarding() -> None:
    fwd = LangfuseForwarder(host="", public_key=None, secret_key=None)
    client = TestClient(create_langfuse_bridge_app(forwarder=fwd))
    assert client.get("/healthz").json()["langfuse_forwarding"] is False

    resp = client.post("/", json={"trace_id": "t1", "prompt_redacted": "PAN 4111 1111 1111 1111 leaked"})
    body = resp.json()
    assert body["accepted"] is True and body["forwarded"] is False
    assert "PAN" in body["late_redactions"]
    assert client.post("/v1/traces", json={"trace_id": "t2", "prompt_redacted": "clean"}).status_code == 200
    stats = client.get("/v1/traces/stats").json()
    assert stats["received"] == 2 and stats["buffered"] == 2 and stats["redactions_applied"] == 1


def test_promotion_bridge_zero_arg_factory_for_container(tmp_path, monkeypatch) -> None:
    from velura_modelops.gates.gitops_promotion import create_promotion_webhook_app_from_env

    monkeypatch.setenv("PROMOTION_GITOPS_DIR", str(tmp_path / "risk-hotpath"))
    monkeypatch.setenv("ROLLBACK_SLA_SECONDS", "60")
    client = TestClient(create_promotion_webhook_app_from_env())
    assert client.get("/healthz").json()["status"] == "ok"
    resp = client.post("/v1/webhooks/alertmanager-rollback", json={"status": "firing", "alerts": []})
    assert resp.status_code == 200 and resp.json()["rolled_back"] is False
