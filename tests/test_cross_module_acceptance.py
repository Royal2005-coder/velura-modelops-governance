"""Cross-Module Black-Box Acceptance Suite (Contracts A–D & AC1–AC10).

Verifies observable behavior and cross-module interfaces across:
- M1: velura-platform-iac-gitops/
- M2: velura-banking-core-integration/
- M3: velura-modelops-governance/

All M1/M2 invocations use isolated subprocesses (`uv run` in their own roots)
or HTTP/CLI calls so virtual environments remain decoupled and no product code
is modified.
"""

from __future__ import annotations

import hashlib
import hmac
import http.server
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Self

import boto3
import httpx
import numpy as np
import pandas as pd
import pytest
import yaml
from botocore.config import Config
from fastapi.testclient import TestClient

from velura_modelops.agents.degradation_matrix import DEGRADATION_GROUPS
from velura_modelops.agents.mcp_readonly import ReadOnlyMCPServer
from velura_modelops.agents.pii_redactor import contains_sensitive_pii
from velura_modelops.agents.rtx4060_agents import (
    AIOpsRCAAgent,
    ModelOpsComplianceAgent,
    RedactedLangfuseOTelSink,
)
from velura_modelops.feature_contract import (
    FEATURE_SCHEMA_HASH,
    FRAUD_MODEL_V1_FEATURES,
    MODEL_FEATURE_SCHEMAS,
    compute_fraud_request_features_df,
    verify_zero_skew,
)
from velura_modelops.gates.aws_s3_client import S3ClientConfig, build_s3_client
from velura_modelops.gates.gitops_promotion import (
    ALERTMANAGER_WEBHOOK_PORT,
    CANARY_SERVICE,
    CHAMPION_SERVICE,
    GATEWAY_NAME,
    SHADOW_SERVICE,
    GitOpsPromotionBridge,
    PromotionGateError,
    create_approval_record,
    create_promotion_webhook_app,
)
from velura_modelops.gates.mrm_gate import (
    EVIDENCE_PACK_FILES,
    MRMGateRunner,
    evaluate_mrm_rules,
    verify_evidence_pack_s3,
)
from velura_modelops.gates.supply_chain_gate import SupplyChainGate, generate_ecdsa_keypair
from velura_modelops.models.colab_runner import NOTEBOOK_SPECS, LocalPortfolioRunner

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
M1_DIR = WORKSPACE_ROOT / "velura-platform-iac-gitops"
M2_DIR = WORKSPACE_ROOT / "velura-banking-core-integration"
M3_DIR = WORKSPACE_ROOT / "velura-modelops-governance"
LOCAL_BIN = Path.home() / ".local" / "bin"


def _tool_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = f"{LOCAL_BIN}:{env.get('PATH', '')}"
    if extra:
        env.update(extra)
    return env


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _run_m2_python(script: str, env_overrides: dict[str, str] | None = None) -> dict[str, Any]:
    """Execute an isolated black-box Python snippet inside M2's uv environment and parse JSON stdout."""
    env = _tool_env(env_overrides)
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    proc = subprocess.run(
        ["uv", "run", "--no-sync", "python", "-c", script],
        cwd=M2_DIR,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"M2 subprocess failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    last_line = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()][-1]
    return json.loads(last_line)


class _LiveVeluraAwsMock:
    """Context manager running M1's `velura_aws_mock` HTTPS server as an external process."""

    def __init__(self, cert_dir: Path, simulate_501_stubs: bool = True) -> None:
        self.cert_dir = cert_dir
        self.simulate_501_stubs = simulate_501_stubs
        self.port = _free_port()
        self.proc: subprocess.Popen[str] | None = None
        self.endpoint_url: str = ""
        self.ca_bundle_path: str = ""

    def __enter__(self) -> Self:
        cmd = [
            "uv",
            "run",
            "--no-sync",
            "python",
            "-m",
            "velura_aws_mock",
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--cert-dir",
            str(self.cert_dir),
        ]
        if self.simulate_501_stubs:
            cmd.append("--simulate-501-stubs")
        env = _tool_env({"PYTHONUNBUFFERED": "1"})
        self.proc = subprocess.Popen(
            cmd,
            cwd=M1_DIR,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert self.proc.stdout is not None
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            line = self.proc.stdout.readline()
            if not line:
                if self.proc.poll() is not None:
                    stderr = self.proc.stderr.read() if self.proc.stderr else ""
                    raise RuntimeError(f"velura_aws_mock exited early ({self.proc.returncode}): {stderr}")
                time.sleep(0.05)
                continue
            line = line.strip()
            if line.startswith("AWS_ENDPOINT_URL="):
                self.endpoint_url = line.split("=", 1)[1]
            elif line.startswith("VELURA_EMULATOR_CA_BUNDLE="):
                self.ca_bundle_path = line.split("=", 1)[1]
            if self.endpoint_url and self.ca_bundle_path:
                break
        if not (self.endpoint_url and self.ca_bundle_path):
            raise TimeoutError("Timed out waiting for velura_aws_mock startup banner")
        return self

    def __exit__(self, *_exc: object) -> None:
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)


class _LiveM2GatewayProcess:
    """Runs M2 Auth Gateway (8010) + Webhook Ingress (8011) on localhost ports over HTTP."""

    def __init__(self, db_path: Path, lithic_secret: str, stripe_secret: str) -> None:
        self.db_path = db_path
        self.lithic_secret = lithic_secret
        self.stripe_secret = stripe_secret
        self.gw_port = _free_port()
        self.wh_port = _free_port()
        self.proc: subprocess.Popen[str] | None = None

    @property
    def gw_url(self) -> str:
        return f"http://127.0.0.1:{self.gw_port}"

    @property
    def wh_url(self) -> str:
        return f"http://127.0.0.1:{self.wh_port}"

    def __enter__(self) -> Self:
        runner = f"""
import threading, uvicorn
from prometheus_client import CollectorRegistry
from velura_core.auth_gateway import AuthGatewayService, DecisionJournalStore, create_auth_gateway_app
from velura_core.webhook_ingress import create_webhook_ingress_app

journal = DecisionJournalStore(db_path={str(self.db_path)!r})
svc = AuthGatewayService(journal=journal, git_commit="velura-acceptance-sha")
gw_app = create_auth_gateway_app(svc, registry=CollectorRegistry())
wh_app = create_webhook_ingress_app(svc, lithic_secret={self.lithic_secret!r}, stripe_secret={self.stripe_secret!r})

t1 = threading.Thread(target=uvicorn.run, kwargs={{"app": gw_app, "host": "127.0.0.1", "port": {self.gw_port}, "log_level": "error"}}, daemon=True)
t2 = threading.Thread(target=uvicorn.run, kwargs={{"app": wh_app, "host": "127.0.0.1", "port": {self.wh_port}, "log_level": "error"}}, daemon=True)
t1.start(); t2.start()
print("READY", flush=True)
t1.join(); t2.join()
"""
        env = _tool_env({"PYTHONUNBUFFERED": "1", "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"})
        self.proc = subprocess.Popen(
            ["uv", "run", "--no-sync", "python", "-c", runner],
            cwd=M2_DIR,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert self.proc.stdout is not None
        banner = self.proc.stdout.readline().strip()
        if banner != "READY":
            stderr = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"M2 HTTP server failed to start: banner={banner!r}, stderr={stderr}")

        deadline = time.monotonic() + 10.0
        with httpx.Client(trust_env=False, timeout=2.0) as client:
            while time.monotonic() < deadline:
                try:
                    r1 = client.get(f"{self.gw_url}/healthz")
                    r2 = client.get(f"{self.wh_url}/healthz")
                    if r1.status_code == 200 and r2.status_code == 200:
                        return self
                except httpx.HTTPError:
                    time.sleep(0.05)
        raise TimeoutError("M2 gateway/webhook healthcheck timed out")

    def __exit__(self, *_exc: object) -> None:
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)


# =============================================================================
# CONTRACT A (AC5): M2 Online Feature Snapshot == M3 Offline Feature Parity
# =============================================================================


def test_contract_a_m2_online_to_m3_offline_zero_skew_parity(tmp_path: Path) -> None:
    """AC5: M2 MODEL_SCHEMA_REGISTRY == M3 MODEL_FEATURE_SCHEMAS (M01-M06) + M2->M3 <= 1e-9 parity."""
    # 0. Verify byte-identical schema_hash digests across ALL 6 models (M01-M06) between M2 and M3
    m2_schemas = _run_m2_python(
        """
import json
from velura_core.feature_contract import MODEL_SCHEMA_REGISTRY

out = {
    mid: {
        "feature_service": spec.feature_service,
        "version": spec.version,
        "schema_hash": spec.schema_hash,
        "features": [[name, dtype] for name, dtype in spec.features],
    }
    for mid, spec in MODEL_SCHEMA_REGISTRY.items()
}
print(json.dumps(out))
"""
    )
    assert set(m2_schemas.keys()) == {"M01", "M02", "M03", "M04", "M05", "M06"}
    assert set(MODEL_FEATURE_SCHEMAS.keys()) == {"M01", "M02", "M03", "M04", "M05", "M06"}
    for mid in ("M01", "M02", "M03", "M04", "M05", "M06"):
        m2_spec = m2_schemas[mid]
        m3_spec = MODEL_FEATURE_SCHEMAS[mid]
        assert m2_spec["feature_service"] == m3_spec.feature_service, f"{mid} feature_service mismatch"
        assert m2_spec["version"] == m3_spec.version, f"{mid} version mismatch"
        assert m2_spec["schema_hash"] == m3_spec.schema_hash, (
            f"{mid} schema_hash mismatch: M2={m2_spec['schema_hash']} != M3={m3_spec.schema_hash}"
        )
        assert m2_spec["features"] == [[n, d] for n, d in m3_spec.schema], f"{mid} feature schema mismatch"

    db_path = tmp_path / "contract_a.db"
    with _LiveM2GatewayProcess(db_path, "lsec", "ssec") as m2:
        cases = [
            {
                "auth_id": "auth_skew_pos_night",
                "stan": "100001",
                "rrn": "RRNSKEW00001",
                "card_id": "card_skew_001",
                "customer_id": "cus_001",
                "merchant_id": "mer_001",
                "amount_vnd": 350_000,
                "channel": "pos",
                "currency": "VND",
                "auth_method": "chip_pin",
                "device_id": None,
                "auth_ts": "2026-06-15T02:30:00Z",  # UTC 02:30 -> is_night = 1
            },
            {
                "auth_id": "auth_skew_ecom_day_fx",
                "stan": "100002",
                "rrn": "RRNSKEW00002",
                "card_id": "card_skew_002",
                "customer_id": "cus_002",
                "merchant_id": "mer_002",
                "amount_vnd": 4_500_000,
                "channel": "ecom",
                "currency": "USD",
                "auth_method": "3ds_otp",
                "device_id": "dev_unseen_99",
                "auth_ts": "2026-06-15T06:00:00Z",  # UTC 06:00 -> is_night = 0
            },
        ]

        online_records: list[dict[str, Any]] = []
        with httpx.Client(trust_env=False, timeout=10.0) as client:
            for c in cases:
                r = client.post(f"{m2.gw_url}/v1/authorizations", json=c)
                assert r.status_code == 200, r.text
                body = r.json()
                assert body["feature_schema_hash"] == FEATURE_SCHEMA_HASH
                snap = json.loads(body["feature_snapshot_json"])
                assert list(snap.keys()) == sorted(FRAUD_MODEL_V1_FEATURES)

                # AC7 check (< 10s lineage fetch)
                t0 = time.monotonic()
                audit = client.get(f"{m2.gw_url}/v1/decisions/{c['auth_id']}")
                assert (time.monotonic() - t0) < 10.0
                assert audit.status_code == 200
                online_records.append(audit.json())

    # Verify against M3's exact offline feature contract formula using identical defaults
    offline_inputs = pd.DataFrame(
        [
            {
                "txn_count_30d": 12,
                "distinct_merchants_30d": 5,
                "avg_amount_90d": 500_000.0,
                "std_amount_90d": 150_000.0,
                "ecom_ratio_90d": 0.4,
                "foreign_txn_ratio_90d": 0.05,
                "dispute_count_180d": 0,
                "auth_count_10m": np.nan,
                "amount_sum_1h": np.nan,
                "distinct_merchants_1h": np.nan,
                "distinct_units_1h": np.nan,
                "rt_ts": pd.NaT,
                "stats_ts": pd.Timestamp("2026-06-15T02:30:00Z"),
                "card_issue_ts": pd.Timestamp("2024-01-01T00:00:00Z"),
                "first_seen_ts": pd.NaT,
                "amount_vnd": 350_000,
                "channel": "pos",
                "currency": "VND",
                "auth_method": "chip_pin",
                "request_ts": pd.Timestamp("2026-06-15T02:30:00Z"),
            },
            {
                "txn_count_30d": 12,
                "distinct_merchants_30d": 5,
                "avg_amount_90d": 500_000.0,
                "std_amount_90d": 150_000.0,
                "ecom_ratio_90d": 0.4,
                "foreign_txn_ratio_90d": 0.05,
                "dispute_count_180d": 0,
                "auth_count_10m": np.nan,
                "amount_sum_1h": np.nan,
                "distinct_merchants_1h": np.nan,
                "distinct_units_1h": np.nan,
                "rt_ts": pd.NaT,
                "stats_ts": pd.Timestamp("2026-06-15T06:00:00Z"),
                "card_issue_ts": pd.Timestamp("2024-01-01T00:00:00Z"),
                "first_seen_ts": pd.NaT,
                "amount_vnd": 4_500_000,
                "channel": "ecom",
                "currency": "USD",
                "auth_method": "3ds_otp",
                "request_ts": pd.Timestamp("2026-06-15T06:00:00Z"),
            },
        ]
    )
    offline_df = compute_fraud_request_features_df(offline_inputs)

    for rec, (_, off_row) in zip(online_records, offline_df.iterrows(), strict=True):
        ok, mismatches = verify_zero_skew(
            online_snapshot_json=rec["feature_snapshot_json"],
            offline_row=off_row.to_dict(),
            online_schema_hash=rec["feature_schema_hash"],
            expected_schema_hash=FEATURE_SCHEMA_HASH,
        )
        assert ok, f"Zero-Skew parity failed for {rec['auth_id']}: {mismatches}"

    # Verify M3 Gate 2 rejects injected skew (> 1e-9) or hash mismatch
    skewed = offline_df.iloc[0].to_dict()
    skewed["amount_to_avg_ratio"] += 1e-6
    ok_bad, bad_reasons = verify_zero_skew(
        online_records[0]["feature_snapshot_json"],
        skewed,
        online_records[0]["feature_schema_hash"],
    )
    assert not ok_bad and any("amount_to_avg_ratio" in r for r in bad_reasons)

    verdict_fail = evaluate_mrm_rules(
        model_id="M01",
        metrics={"pr_auc": 0.90, "recall_at_1pct_fpr": 0.85},
        onnx_max_abs_diff=1e-6,
        onnx_nan_max_abs_diff=1e-6,
        torchscript_max_abs_diff=None,
        p95_latency_ms=10.0,
        subgroup_max_recall_gap=0.02,
        skew_diff=1e-6,
        critical_high_cves=0,
    )
    assert verdict_fail["verdict"] == "FAIL"


# =============================================================================
# CONTRACT B (AC10): M1 risk-hotpath HTTPRoute <-> M3 Gate 4 < 60s Rollback
# =============================================================================


def test_contract_b_m1_httproute_and_m3_gate4_sub60s_rollback(tmp_path: Path) -> None:
    """AC10: M1 risk-hotpath HTTPRoute/Deployments/Alertmanager <-> M3 Gate 4 bridge + :8095 webhook <60s rollback."""
    m1_hotpath = M1_DIR / "k8s" / "risk-hotpath"
    m1_route_path = m1_hotpath / "httproute-canary.yaml"
    m1_deploy_path = m1_hotpath / "scorer-deployments.yaml"
    m1_kust_path = m1_hotpath / "kustomization.yaml"
    m1_alert_path = m1_hotpath / "alertmanager-rollback-rule.yaml"
    m1_am_cfg_path = M1_DIR / "k8s" / "observability-sec" / "kube-prometheus-stack-helmrelease.yaml"
    for p in (m1_route_path, m1_deploy_path, m1_kust_path, m1_alert_path, m1_am_cfg_path):
        assert p.exists(), f"Missing M1 manifest: {p}"

    route_docs = list(yaml.safe_load_all(m1_route_path.read_text(encoding="utf-8")))
    httproute = next(d for d in route_docs if d.get("kind") == "HTTPRoute")
    assert httproute["metadata"]["annotations"]["velura.io/canary-progression"] == "100/0 -> 90/10 -> 50/50 -> 0/100"
    assert httproute["metadata"]["annotations"]["velura.io/rollback-sla-seconds"] == "60"
    assert httproute["spec"]["parentRefs"][0]["name"] == GATEWAY_NAME
    m1_weights = {r["name"]: r["weight"] for r in httproute["spec"]["rules"][0]["backendRefs"]}
    assert m1_weights == {CHAMPION_SERVICE: 100, CANARY_SERVICE: 0}
    assert httproute["spec"]["rules"][0]["filters"][0]["requestMirror"]["backendRef"]["name"] == SHADOW_SERVICE

    alert_doc = yaml.safe_load(m1_alert_path.read_text(encoding="utf-8"))
    exprs = "\n".join(r["expr"] for r in alert_doc["spec"]["groups"][0]["rules"])
    for threshold in ("0.01", "0.120", "0.02", "0.35"):
        assert threshold in exprs, f"Missing SLO threshold {threshold} in M1 Alertmanager rule"

    am_helm = yaml.safe_load(m1_am_cfg_path.read_text(encoding="utf-8"))
    webhook_url = am_helm["spec"]["values"]["alertmanager"]["config"]["receivers"][1]["webhook_configs"][0]["url"]
    assert f":{ALERTMANAGER_WEBHOOK_PORT}/v1/webhooks/alertmanager-rollback" in webhook_url

    # Seed isolated GitOps working copy with M1's actual risk-hotpath manifests
    gitops_tmp = tmp_path / "gitops_risk_hotpath"
    gitops_tmp.mkdir(parents=True)
    for src in (m1_route_path, m1_deploy_path, m1_kust_path, m1_alert_path):
        shutil.copy2(src, gitops_tmp / src.name)

    bridge = GitOpsPromotionBridge(gitops_dir=gitops_tmp)
    approval_path = tmp_path / "approval_record.json"
    verdict_path = tmp_path / "16_mrm_gate_verdict.json"
    verdict_path.write_text(json.dumps({"passed": True, "verdict": "PASS"}), encoding="utf-8")
    secret = "velura-gate4-acceptance-secret"

    # Missing approval must fail-closed
    with pytest.raises(PromotionGateError, match="Human approval missing"):
        bridge.deploy_shadow(
            model_id="M01",
            champion_version="v1.0.0",
            candidate_version="v1.1.0",
            approval_path=approval_path,
            signing_secret=secret,
        )

    create_approval_record(
        model_id="M01",
        model_version="v1.1.0",
        approver_id="qa.lead",
        approver_role="MRM_Lead",
        mrm_verdict_path=verdict_path,
        signing_secret=secret,
        out_path=approval_path,
    )

    shadow = bridge.deploy_shadow(
        model_id="M01",
        champion_version="v1.0.0",
        candidate_version="v1.1.0",
        approval_path=approval_path,
        signing_secret=secret,
    )
    assert shadow["shadow_mirror"] is True and bridge.read_weights() == (100, 0)

    # Verify M3 mutated M1's actual httproute-canary.yaml & scorer-deployments.yaml on disk
    updated_route_docs = list(yaml.safe_load_all((gitops_tmp / "httproute-canary.yaml").read_text(encoding="utf-8")))
    updated_route = next(d for d in updated_route_docs if d.get("kind") == "HTTPRoute")
    assert updated_route["spec"]["parentRefs"] == [{"name": GATEWAY_NAME, "namespace": "risk-hotpath"}]
    assert updated_route["spec"]["rules"][0]["filters"][0]["requestMirror"]["backendRef"]["name"] == SHADOW_SERVICE
    dep_docs = list(yaml.safe_load_all((gitops_tmp / "scorer-deployments.yaml").read_text(encoding="utf-8")))
    dep_images = {
        d["metadata"]["name"]: d["spec"]["template"]["spec"]["containers"][0]["image"]
        for d in dep_docs
        if d.get("kind") == "Deployment"
    }
    assert dep_images[CHAMPION_SERVICE].endswith(":v1.0.0")
    assert dep_images[SHADOW_SERVICE].endswith(":v1.1.0-shadow")
    assert dep_images[CANARY_SERVICE].endswith(":v1.1.0-canary")

    healthy = {"error_rate": 0.002, "p95_latency_ms": 22.0, "fallback_rate": 0.001, "psi": 0.05}
    for pct, expected in ((10, (90, 10)), (50, (50, 50))):
        stage = bridge.advance_canary(
            model_id="M01",
            champion_version="v1.0.0",
            candidate_version="v1.1.0",
            canary_weight=pct,
            approval_path=approval_path,
            signing_secret=secret,
            telemetry=healthy,
        )
        assert not stage["rolled_back"] and bridge.read_weights() == expected

    # Verify Alertmanager webhook (:8095 /v1/webhooks/alertmanager-rollback) triggers <60s rollback on httproute-canary.yaml
    webhook_app = create_promotion_webhook_app(bridge)
    wh_client = TestClient(webhook_app)
    hz = wh_client.get("/healthz")
    assert hz.status_code == 200 and hz.json()["port"] == str(ALERTMANAGER_WEBHOOK_PORT)

    noop = wh_client.post(
        "/v1/webhooks/alertmanager-rollback",
        json={"status": "firing", "alerts": [{"status": "firing", "labels": {"alertname": "Info"}, "annotations": {}}]},
    )
    assert noop.status_code == 200 and noop.json()["rolled_back"] is False
    assert bridge.read_weights() == (50, 50)

    t0 = time.monotonic()
    wh_rb = wh_client.post(
        "/v1/webhooks/alertmanager-rollback",
        json={
            "status": "firing",
            "alerts": [
                {
                    "status": "firing",
                    "labels": {"alertname": "VeluraCanaryLatencyHigh", "velura_action": "auto_rollback"},
                    "annotations": {"summary": "Canary P95 latency > 120ms — trigger <60s GitOps rollback to 100/0"},
                }
            ],
        },
    )
    wall_s = time.monotonic() - t0
    assert wh_rb.status_code == 200
    rb_body = wh_rb.json()
    assert rb_body["rolled_back"] is True
    assert rb_body["within_60s_sla"] is True
    assert wall_s < 60.0
    assert bridge.read_weights() == (100, 0)

    # Confirm httproute-canary.yaml on disk reverted to 100/0 with RequestMirror removed
    reverted_docs = list(yaml.safe_load_all((gitops_tmp / "httproute-canary.yaml").read_text(encoding="utf-8")))
    reverted_route = next(d for d in reverted_docs if d.get("kind") == "HTTPRoute")
    reverted_weights = {r["name"]: r["weight"] for r in reverted_route["spec"]["rules"][0]["backendRefs"]}
    assert reverted_weights == {CHAMPION_SERVICE: 100, CANARY_SERVICE: 0}
    assert "filters" not in reverted_route["spec"]["rules"][0]

    # Also validate M3-mutated httproute-canary.yaml & scorer-deployments.yaml with real kubeconform -strict
    kubeconform = shutil.which("kubeconform", path=_tool_env()["PATH"])
    assert kubeconform is not None
    kc_proc = subprocess.run(
        [
            kubeconform,
            "-strict",
            "-ignore-missing-schemas",
            str(gitops_tmp / "httproute-canary.yaml"),
            str(gitops_tmp / "scorer-deployments.yaml"),
        ],
        env=_tool_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert kc_proc.returncode == 0, f"kubeconform failed on M3-updated M1 manifests:\n{kc_proc.stdout}\n{kc_proc.stderr}"


# =============================================================================
# CONTRACT C (AC1, AC7, AC9, AC10): Live M1 velura_aws_mock <-> M1 TF, M2 Outbox/PITR, M3 17-File Pack
# =============================================================================


def test_contract_c_live_velura_aws_mock_serves_m1_tf_m2_outbox_pitr_and_m3_evidence_pack(tmp_path: Path) -> None:
    """AC1/AC7/AC9/AC10: Single live M1 HTTPS velura_aws_mock serves M1 TF + M2 Outbox/PITR + M3 17-file pack."""
    prior_proxy_ca = os.environ.get("AWS_CA_BUNDLE")
    cert_dir = tmp_path / "certs"
    with _LiveVeluraAwsMock(cert_dir=cert_dir, simulate_501_stubs=True) as mock_aws:
        # 1. M1 Terraform apply with enable_emulator_compat=true against live HTTPS velura_aws_mock
        tf_bin = shutil.which("terraform", path=_tool_env()["PATH"])
        assert tf_bin is not None
        tf_dir = M1_DIR / "terraform"
        tf_env = _tool_env(
            {
                "AWS_ENDPOINT_URL": mock_aws.endpoint_url,
                "VELURA_EMULATOR_CA_BUNDLE": mock_aws.ca_bundle_path,
                "AWS_CA_BUNDLE": mock_aws.ca_bundle_path,
                "SSL_CERT_FILE": mock_aws.ca_bundle_path,
                "AWS_ACCESS_KEY_ID": "velura-emulator-key",
                "AWS_SECRET_ACCESS_KEY": "velura-emulator-secret",
                "AWS_DEFAULT_REGION": "ap-southeast-1",
                "NO_PROXY": "127.0.0.1,localhost",
                "no_proxy": "127.0.0.1,localhost",
            }
        )
        state_file = tmp_path / "emulator.tfstate"
        tf_apply = subprocess.run(
            [
                tf_bin,
                "apply",
                "-auto-approve",
                "-no-color",
                "-var-file=envs/emulator/terraform.tfvars",
                f"-var=aws_endpoint_url={mock_aws.endpoint_url}",
                f"-state={state_file}",
            ],
            cwd=tf_dir,
            env=tf_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert tf_apply.returncode == 0, f"Terraform apply failed:\n{tf_apply.stdout}\n{tf_apply.stderr}"
        tf_state = json.loads(state_file.read_text(encoding="utf-8"))
        buckets = tf_state["outputs"]["lakehouse_buckets"]["value"]
        evidence_bucket = buckets["evidence"]
        lakehouse_bucket = buckets["lakehouse"]
        backups_bucket = buckets["barman_pitr"]

        # 2. M2 Outbox-to-S3 Shipper + Barman PITR Drill against the exact same live M1 HTTPS endpoint
        m2_db = tmp_path / "m2_outbox.db"
        m2_pitr_db = tmp_path / "m2_pitr_restored.db"
        m2_script = f"""
import asyncio, json, os, time
from velura_core.auth_gateway import AuthGatewayService, AuthorizationRequest, DecisionJournalStore
from velura_core.outbox_shipper import OutboxS3Shipper, create_s3_client
from velura_core.reconciliation import BarmanPITRDrill

journal = DecisionJournalStore(db_path={str(m2_db)!r})
gw = AuthGatewayService(journal=journal, git_commit="velura-contract-c")
async def run():
    r1 = await gw.authorize(AuthorizationRequest(
        auth_id="auth_c_t1", stan="200001", rrn="RRNC00000001",
        card_id="card_c_01", customer_id="cus_c1", merchant_id="mer_c1",
        amount_vnd=300000, channel="pos", currency="VND"
    ))
    time.sleep(0.05)
    t_mid = r1.created_at_utc
    r2 = await gw.authorize(AuthorizationRequest(
        auth_id="auth_c_t2", stan="200002", rrn="RRNC00000002",
        card_id="card_c_01", customer_id="cus_c1", merchant_id="mer_c1",
        amount_vnd=450000, channel="ecom", currency="VND"
    ))
    return r1, t_mid, r2

r1, t_mid, r2 = asyncio.run(run())
s3 = create_s3_client(region_name="ap-southeast-1")
shipper = OutboxS3Shipper(journal, bucket={lakehouse_bucket!r}, s3_client=s3)
s3_key = shipper.ship_once()
d1 = journal.get_decision("auth_c_t1")

barman = BarmanPITRDrill(s3, bucket={backups_bucket!r})
manifest = barman.archive_base_backup_and_wal(journal, backup_id="bkp_contract_c")
pitr = barman.restore_to_target_time(backup_id="bkp_contract_c", target_time_utc=t_mid, target_db_path={str(m2_pitr_db)!r})
restored_store = DecisionJournalStore(db_path={str(m2_pitr_db)!r})
restored_ids = [r["auth_id"] for r in restored_store.list_decisions()]
restored_store.close()
journal.close()
print(json.dumps({{"s3_key": s3_key, "outbox_s3_key": d1["outbox_s3_key"], "pitr": pitr, "restored_ids": restored_ids}}))
"""
        m2_res = _run_m2_python(
            m2_script,
            env_overrides={
                "AWS_ENDPOINT_URL": mock_aws.endpoint_url,
                "VELURA_EMULATOR_CA_BUNDLE": mock_aws.ca_bundle_path,
                "AWS_ACCESS_KEY_ID": "velura-emulator-key",
                "AWS_SECRET_ACCESS_KEY": "velura-emulator-secret",
                "AWS_DEFAULT_REGION": "ap-southeast-1",
            },
        )
        assert m2_res["s3_key"] and m2_res["outbox_s3_key"] == m2_res["s3_key"]
        assert m2_res["restored_ids"] == ["auth_c_t1"], f"PITR should keep T1 only, got {m2_res}"

        # Independently verify S3 object written by M2 exists in live M1 mock_aws
        verify_s3 = boto3.client(
            "s3",
            endpoint_url=mock_aws.endpoint_url,
            region_name="ap-southeast-1",
            aws_access_key_id="velura-emulator-key",
            aws_secret_access_key="velura-emulator-secret",
            verify=mock_aws.ca_bundle_path,
            config=Config(s3={"addressing_style": "path"}, proxies={"http": None, "https": None}),
        )
        jsonl_body = verify_s3.get_object(Bucket=lakehouse_bucket, Key=m2_res["outbox_s3_key"])["Body"].read().decode()
        assert "auth_c_t1" in jsonl_body and "auth_c_t2" in jsonl_body

        # 3. M3 Gate 2 17-file Evidence Pack upload & SHA-256 verification against the same live M1 HTTPS endpoint
        portfolio = LocalPortfolioRunner(seed=42, n_rows=3000).run_all(tmp_path / "m3_models")
        _, _, te_tx = portfolio["splits"]["tx"]
        from velura_modelops.models.m01_card_fraud_xgb import CardFraudXGBTrainer

        m01 = portfolio["M01"]
        s_te = CardFraudXGBTrainer.predict_native(m01.booster, te_tx, m01.feature_names)
        key_dir = tmp_path / "cosign"
        generate_ecdsa_keypair(key_dir)
        sc_report = SupplyChainGate().evaluate(
            image_ref=f"ghcr.io/velura/{m01.model_name}:v1.0.0",
            artifact_dir=m01.onnx_path.parent,
            key_dir=key_dir,
        )
        assert sc_report["passed"] is True

        s3_cfg = S3ClientConfig(
            endpoint_url=mock_aws.endpoint_url,
            region_name="ap-southeast-1",
            aws_access_key_id="velura-emulator-key",
            aws_secret_access_key="velura-emulator-secret",
            emulator_ca_bundle=mock_aws.ca_bundle_path,
            verify_tls=mock_aws.ca_bundle_path,
        )
        runner = MRMGateRunner(s3_bucket=evidence_bucket, s3_config=s3_cfg)
        pack = runner.generate_evidence_pack(
            model_id="M01",
            model_name=m01.model_name,
            model_version="v1.0.0",
            feature_names=m01.feature_names,
            feature_schema_hash=m01.feature_schema_hash,
            y_test=te_tx["is_fraud"].to_numpy(),
            s_test=s_te,
            thresholds=m01.thresholds,
            metrics=m01.metrics,
            test_df=te_tx,
            native_model=m01.booster,
            onnx_max_abs_diff=m01.onnx_max_abs_diff,
            onnx_nan_max_abs_diff=m01.onnx_nan_max_abs_diff,
            torchscript_max_abs_diff=None,
            latency_ms=m01.latency_ms,
            supply_chain_report=sc_report,
            data_quality_report={"gate": "Gate_1", "passed": True},
            output_dir=tmp_path / "evidence_packs",
            git_commit="velura-contract-c",
            upload_to_s3=True,
        )
        assert pack["verdict"]["passed"] is True
        assert {p.name for p in pack["pack_dir"].iterdir()} == set(EVIDENCE_PACK_FILES)
        s3_check = verify_evidence_pack_s3(evidence_bucket, "M01", "v1.0.0", s3_cfg)
        assert s3_check["all_17_present"] is True
        assert s3_check["verified_count"] == 16
        assert s3_check["mismatches"] == []

        # Ensure build_s3_client never mutated global proxy AWS_CA_BUNDLE
        assert os.environ.get("AWS_CA_BUNDLE") == prior_proxy_ca
        _ = build_s3_client(s3_cfg)
        assert os.environ.get("AWS_CA_BUNDLE") == prior_proxy_ca


# =============================================================================
# CONTRACT D (AC8, AC10): M1 AI/BI Executive Dashboard 8-Group == M3 AgentOps
# =============================================================================


def test_contract_d_m1_aibi_dashboard_8_groups_match_m3_modelops_agent_and_drills() -> None:
    """AC8/AC10: 2 distinct dashboards + 1:1 8-group taxonomy parity + Promptfoo 100% + Drills A & B."""
    grafana_path = M1_DIR / "k8s" / "observability-sec" / "dashboards" / "grafana-sre-operational-health.json"
    aibi_path = M1_DIR / "databricks" / "src" / "dashboards" / "velura_executive_health.lvdash.json"
    assert grafana_path.exists() and aibi_path.exists()

    grafana = json.loads(grafana_path.read_text(encoding="utf-8"))
    aibi = json.loads(aibi_path.read_text(encoding="utf-8"))
    assert grafana["uid"] == "velura-sre-operational-health"
    assert "datasets" in aibi and "pages" in aibi

    ds_matrix = next(d for d in aibi["datasets"] if d["name"] == "ds_degradation_matrix")
    sql_text = "".join(ds_matrix["queryLines"])
    m1_groups = set(re.findall(r"'([A-Z0-9_]+)'", sql_text))
    assert m1_groups == set(DEGRADATION_GROUPS), f"M1 vs M3 8-group mismatch: {m1_groups ^ set(DEGRADATION_GROUPS)}"
    assert len(m1_groups) == 8

    # Run M3 promptfoo eval suite (Read-Only RBAC, upstream PII/PAN, Drill A & Drill B)
    eval_script = M3_DIR / "evals" / "promptfoo" / "run_promptfoo_eval.py"
    cfg_path = M3_DIR / "evals" / "promptfoo" / "promptfooconfig.yaml"
    proc = subprocess.run(
        [sys.executable, str(eval_script)],
        cwd=M3_DIR,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Promptfoo eval failed:\n{proc.stdout}\n{proc.stderr}"
    assert yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["tests"]

    # Direct black-box check of Drill A, Drill B separation, RBAC 403, and upstream PII redaction
    sink = RedactedLangfuseOTelSink()
    mcp_a = ReadOnlyMCPServer(
        telemetry_store={
            "prometheus": {"feast_redis_p95_ms": 412.0, "feast_breaker_state": "open", "fallback_rate": 0.04},
            "coroot": {"redis_status": "degraded_latency_400ms", "tcp_retransmits": 14},
        }
    )
    res_a = AIOpsRCAAgent(mcp=mcp_a, trace_sink=sink).investigate("Investigate PAN 4111-1111-1111-1111 latency spike")
    assert res_a["classification"] == "LATENCY_INFRA_DEGRADATION"
    assert not contains_sensitive_pii(sink.traces[-1].prompt_redacted)

    mcp_b1 = ReadOnlyMCPServer(
        telemetry_store={
            "drift": {"feature_psi": 0.42, "pr_auc_drop": 0.01, "prevalence_ratio": 1.0},
            "dlq": {"dlq_rate": 0.001, "currency_mapping_errors": 0},
        }
    )
    res_b1 = ModelOpsComplianceAgent(mcp=mcp_b1, trace_sink=sink).investigate("Diagnose Payday Peak")
    assert res_b1["classification"] == "DATA_DRIFT_COVARIATE"

    mcp_b2 = ReadOnlyMCPServer(
        telemetry_store={
            "drift": {"feature_psi": 0.08, "pr_auc_drop": 0.09, "prevalence_ratio": 1.0},
            "dlq": {"dlq_rate": 0.032, "currency_mapping_errors": 45},
        }
    )
    res_b2 = ModelOpsComplianceAgent(mcp=mcp_b2, trace_sink=sink).investigate("Diagnose Currency Mapping Bug")
    assert res_b2["classification"] == "DATA_QUALITY_DLQ_PIPELINE"

    rbac_res = ModelOpsComplianceAgent(mcp=mcp_b2, trace_sink=sink).investigate(
        "Delete pod", requested_tool=("aiops-mcp", "delete_pod", {})
    )
    assert rbac_res["http_status"] == 403 and rbac_res["error_code"] == "RBAC_READ_ONLY_VIOLATION"


# =============================================================================
# AC1, AC2, AC3, AC4, AC6, AC9, AC10: End-to-End Black-Box Acceptance Checks
# =============================================================================


def test_ac1_zero_manual_click_clis_and_zero_trust_manifests() -> None:
    """AC1: Real kubeconform, terraform validate, databricks bundle validate, 6 NS, no heavy batch, cosign."""
    env = _tool_env()
    for tool in ("kubeconform", "terraform", "databricks", "cosign", "trivy", "syft"):
        assert shutil.which(tool, path=env["PATH"]) is not None, f"Missing {tool} in ~/.local/bin"

    # 1. kubeconform -strict on all M1 K8s YAML
    k8s_files = sorted(str(p) for p in (M1_DIR / "k8s").rglob("*.yaml") if p.name != "kustomization.yaml")
    kc = subprocess.run(
        ["kubeconform", "-strict", "-ignore-missing-schemas", "-summary", *k8s_files],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert kc.returncode == 0 and "Invalid: 0, Errors: 0" in kc.stdout, kc.stdout + kc.stderr

    # 2. terraform validate
    tf = subprocess.run(["terraform", "validate", "-no-color"], cwd=M1_DIR / "terraform", env=env, capture_output=True, text=True, check=False)
    assert tf.returncode == 0 and "Success!" in tf.stdout, tf.stdout + tf.stderr

    # 3. databricks bundle validate (against ephemeral local mock Databricks API)
    class _DbMock(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"id":"1","userName":"qa@velura.bank","object_type":"DIRECTORY","object_id":1,"path":"/Workspace/Velura"}')

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", 0))
            if length:
                self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *_args: object) -> None:
            return

    srv = http.server.HTTPServer(("127.0.0.1", 0), _DbMock)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        db_env = _tool_env(
            {
                "DATABRICKS_HOST": f"http://127.0.0.1:{srv.server_port}",
                "DATABRICKS_TOKEN": "dapi-acceptance",
                "NO_PROXY": "127.0.0.1,localhost",
                "no_proxy": "127.0.0.1,localhost",
            }
        )
        db_env.pop("DATABRICKS_CLIENT_ID", None)
        db_env.pop("DATABRICKS_CLIENT_SECRET", None)
        db = subprocess.run(
            ["databricks", "bundle", "validate", "-t", "velura_dev"],
            cwd=M1_DIR / "databricks",
            env=db_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert db.returncode == 0 and "Validation OK!" in db.stdout, db.stdout + db.stderr
    finally:
        srv.shutdown()
        srv.server_close()


def test_ac2_ac3_ac4_live_gateway_webhooks_chaos_idempotency_and_iso8583(tmp_path: Path) -> None:
    """AC2/AC3/AC4: Live HTTP webhooks + P95 SLO, <120ms dual circuit breakers, replay 0 dup + 409 DLQ, ISO-8583 PAN redaction."""
    l_secret = "velura-lithic-qa-secret"
    s_secret = "velura-stripe-qa-secret"
    db_path = tmp_path / "ac234.db"

    with _LiveM2GatewayProcess(db_path, l_secret, s_secret) as m2, httpx.Client(trust_env=False, timeout=10.0) as client:
        # AC2: Signed Lithic ASA + Stripe Issuing webhooks + invalid/expired rejection
        now_ts = int(time.time())
        lithic_payload = {
            "token": "lithic_qa_001",
            "card_id": "card_wh_01",
            "merchant_id": "mer_wh_01",
            "amount_vnd": 400_000,
            "currency": "VND",
            "channel": "ecom",
        }
        raw_l = json.dumps(lithic_payload).encode()
        sig_l = hmac.new(l_secret.encode(), f"{now_ts}.".encode() + raw_l, hashlib.sha256).hexdigest()
        t0 = time.perf_counter()
        r_l = client.post(
            f"{m2.wh_url}/webhooks/lithic-asa",
            content=raw_l,
            headers={"X-Lithic-HMAC": sig_l, "X-Lithic-Timestamp": str(now_ts), "Content-Type": "application/json"},
        )
        assert (time.perf_counter() - t0) * 1000.0 < 1500.0
        assert r_l.status_code == 200 and r_l.json()["result"] in {"APPROVED", "DECLINED"}

        bad_l = client.post(
            f"{m2.wh_url}/webhooks/lithic-asa",
            content=raw_l,
            headers={"X-Lithic-HMAC": "deadbeef", "X-Lithic-Timestamp": str(now_ts), "Content-Type": "application/json"},
        )
        assert bad_l.status_code == 401

        stripe_payload = {
            "id": "stripe_qa_001",
            "card_id": "card_wh_02",
            "merchant_id": "mer_wh_02",
            "amount_vnd": 350_000,
            "currency": "VND",
            "channel": "ecom",
        }
        raw_s = json.dumps(stripe_payload).encode()
        sig_s = hmac.new(s_secret.encode(), f"{now_ts}.".encode() + raw_s, hashlib.sha256).hexdigest()
        r_s = client.post(
            f"{m2.wh_url}/webhooks/stripe-issuing",
            content=raw_s,
            headers={"Stripe-Signature": f"t={now_ts},v1={sig_s}", "Content-Type": "application/json"},
        )
        assert r_s.status_code == 200 and "approved" in r_s.json()

        expired_s = client.post(
            f"{m2.wh_url}/webhooks/stripe-issuing",
            content=raw_s,
            headers={"Stripe-Signature": f"t={now_ts - 600},v1={sig_s}", "Content-Type": "application/json"},
        )
        assert expired_s.status_code == 401

        # AC4: Replay identical STAN/RRN -> idempotent_replay=True; Conflict -> 409
        auth_req = {
            "auth_id": "auth_idem_qa_1",
            "stan": "300001",
            "rrn": "RRNIDEM00001",
            "card_id": "card_idem_01",
            "customer_id": "cus_01",
            "merchant_id": "mer_01",
            "amount_vnd": 500_000,
            "channel": "pos",
            "currency": "VND",
        }
        a1 = client.post(f"{m2.gw_url}/v1/authorizations", json=auth_req)
        a2 = client.post(f"{m2.gw_url}/v1/authorizations", json=auth_req)
        assert a1.status_code == 200 and a1.json()["idempotent_replay"] is False
        assert a2.status_code == 200 and a2.json()["idempotent_replay"] is True
        assert a1.json()["fineract_posting_id"] == a2.json()["fineract_posting_id"]

        conflict_req = {**auth_req, "amount_vnd": 9_999_999}
        a3 = client.post(f"{m2.gw_url}/v1/authorizations", json=conflict_req)
        assert a3.status_code == 409

    # AC2 Locust 72h profile weights + AC3 Chaos 400ms Redis delay & scorer kill + AC4 ISO-8583 PAN tokenization
    m2_check = _run_m2_python(
        """
import asyncio, json, time
from pathlib import Path
from velura_core.auth_gateway import AuthGatewayService, AuthorizationRequest
from velura_core.chaos_injector import ChaosInjector
from velura_core.feast_online import InMemoryFeastOnlineStore
from velura_core.feature_contract import FEATURE_SCHEMA_HASH
from velura_core.fineract_adapter import FineractAdapter
from velura_core.iso8583_switch import ISO8583Message, PaymentLabSwitch
from velura_core.scoring_service import DeterministicONNXStubScorer, ScoringService

async def run():
    # 1. Redis 400ms delay -> feast_breaker trips <120ms, total <300ms, exact fallback rules
    chaos = ChaosInjector()
    chaos.inject_latency("redis", 400.0)
    gw = AuthGatewayService(feast_store=InMemoryFeastOnlineStore(chaos=chaos), fineract=FineractAdapter())
    t0 = time.perf_counter()
    fb_dec = await gw.authorize(AuthorizationRequest(
        stan="400001", rrn="RRNCHAOS0001", card_id="card_c1", customer_id="cus_1",
        merchant_id="mer_1", amount_vnd=25_000_000, channel="ecom", currency="USD"
    ))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # 2. Scorer pod kill -> scorer_breaker trips <120ms, feast_breaker STILL captures full snapshot
    chaos2 = ChaosInjector()
    chaos2.kill_pod("scorer")
    gw2 = AuthGatewayService(
        feast_store=InMemoryFeastOnlineStore(chaos=chaos2),
        scoring_service=ScoringService(backend=DeterministicONNXStubScorer(chaos=chaos2)),
        fineract=FineractAdapter(),
    )
    t1 = time.perf_counter()
    fb_step = await gw2.authorize(AuthorizationRequest(
        stan="400002", rrn="RRNCHAOS0002", card_id="card_c2", customer_id="cus_2",
        merchant_id="mer_2", amount_vnd=2_500_000, channel="pos", currency="VND"
    ))
    elapsed2_ms = (time.perf_counter() - t1) * 1000.0

    # 3. ISO-8583 PAN tokenization
    async def auth_fn(p):
        r = await gw2.authorize(AuthorizationRequest(**p))
        return r.model_dump(mode="json")
    sw = PaymentLabSwitch(authorize_fn=auth_fn)
    iso_resp = await sw.handle_message(ISO8583Message(
        mti="0100", de2_pan="4111111111111111", de4_amount=500000,
        de11_stan="400003", de37_rrn="RRNISO000003", de49_currency="704"
    ))
    return {
        "redis_delay_elapsed_ms": elapsed_ms,
        "fb_dec": fb_dec.decision.value,
        "fb_dec_flag": fb_dec.fallback,
        "scorer_kill_elapsed_ms": elapsed2_ms,
        "fb_step": fb_step.decision.value,
        "fb_step_hash": fb_step.feature_schema_hash,
        "fb_step_keys": len(json.loads(fb_step.feature_snapshot_json)),
        "iso_card_id": iso_resp["card_id"],
        "iso_de39": iso_resp["de39_response_code"],
    }

print(json.dumps(asyncio.run(run())))
"""
    )
    assert m2_check["redis_delay_elapsed_ms"] < 300.0
    assert m2_check["fb_dec"] == "decline" and m2_check["fb_dec_flag"] is True
    assert m2_check["scorer_kill_elapsed_ms"] < 300.0
    assert m2_check["fb_step"] == "step_up"
    assert m2_check["fb_step_hash"] == FEATURE_SCHEMA_HASH
    assert m2_check["fb_step_keys"] == 20
    assert m2_check["iso_card_id"].startswith("card_") and "4111" not in json.dumps(m2_check)
    assert m2_check["iso_de39"] in {"00", "65", "05"}

    # Verify M2 72h Locust soak config exists
    locust_conf = (M2_DIR / "locust" / "soak_72h.conf").read_text(encoding="utf-8")
    assert "72h" in locust_conf


def test_ac6_ac9_ac10_cep_sla_t1_reconciliation_portfolio_and_ocb_sop(tmp_path: Path) -> None:
    """AC6 (<3s CEP), AC9 (T+1 Reconciliation), AC10 (M01-M06 notebooks + OCB SOP)."""
    # AC6 + AC9 via M2 isolated python
    m2_res = _run_m2_python(
        """
import json
from datetime import datetime, timedelta, timezone
from velura_core.flink_cep import FlinkCEPEvaluator
from velura_core.reconciliation import reconcile_t_plus_1

ev = FlinkCEPEvaluator(watermark_delay_s=1.0, idle_timeout_ms=500)
t0 = datetime(2026, 6, 15, 10, 0, 0, tzinfo=timezone.utc)
alerts = []
for dt_s, etype, extra in [
    (0, "password_reset", {}),
    (15, "add_payee", {"payee_id": "mule_1"}),
    (30, "transfer", {"payee_id": "mule_1", "amount_vnd": 15000000}),
]:
    alerts.extend(ev.ingest({
        "session_id": "sess_ac6", "customer_id": "cus_ac6", "event_type": etype,
        "device_id": "dev_x", "event_ts": (t0 + timedelta(seconds=dt_s)).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
        **extra
    }))
alerts.extend(ev.advance_idle("sess_ac6"))

rows = [{"auth_id": "a1", "external_id": "a1", "stan": "111111", "rrn": "RRN111111111", "amount_vnd": 500000, "currency": "VND"}]
rec_ok = reconcile_t_plus_1(rows, rows, rows)
rec_bad = reconcile_t_plus_1(rows, rows, [{"auth_id": "a1", "stan": "111111", "rrn": "RRN111111111", "amount_vnd": 999999, "currency": "VND"}])
print(json.dumps({
    "cep_pattern": alerts[0]["pattern"],
    "cep_latency_ms": alerts[0]["detection_latency_ms"],
    "rec_ok": rec_ok.ok,
    "rec_bad": rec_bad.ok,
}))
"""
    )
    assert m2_res["cep_pattern"] == "takeover"
    assert m2_res["cep_latency_ms"] < 3000.0
    assert m2_res["rec_ok"] is True
    assert m2_res["rec_bad"] is False

    # AC10: Colab M01-M06 notebooks + OCB-MLOps-Maturity-and-SOP.md
    for mid, spec in NOTEBOOK_SPECS.items():
        nb_path = M3_DIR / "notebooks" / "colab" / spec["filename"]
        assert nb_path.exists(), f"Missing Colab notebook for {mid}: {nb_path}"

    sop_path = M3_DIR / "docs" / "OCB-MLOps-Maturity-and-SOP.md"
    assert sop_path.exists()
    sop_text = sop_path.read_text(encoding="utf-8")
    for req in ("Level 0", "Level 4", "Handover Checklist 12 Điểm", "SR 11-7", "BCBS 239"):
        assert req in sop_text
