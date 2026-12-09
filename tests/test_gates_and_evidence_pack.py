"""Tests for 4 CI/CD/CT/CM Gates, 17-File Evidence Pack on S3/aws-emulator & < 60s Rollback."""

from __future__ import annotations

import datetime as dt
import json
import os
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient
from moto.server import ThreadedMotoServer

from velura_modelops.feature_contract import (
    FEATURE_SCHEMA_HASH,
    FRAUD_MODEL_V1_FEATURES,
    canonical_feature_snapshot_json,
    compute_fraud_request_features_df,
    generate_synthetic_fraud_dataset,
)
from velura_modelops.gates.aws_s3_client import S3ClientConfig, build_s3_client
from velura_modelops.gates.data_unit_gate import DataValidator, TimeSplitter, run_data_unit_gate
from velura_modelops.gates.gitops_promotion import (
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
from velura_modelops.gates.supply_chain_gate import (
    SupplyChainGate,
    generate_ecdsa_keypair,
    scan_cves_trivy,
)
from velura_modelops.models.colab_runner import LocalPortfolioRunner


def test_gate1_time_splitter_60d_embargo_and_data_validator() -> None:
    splitter = TimeSplitter(label_as_of=dt.date(2026, 8, 31))
    win = splitter.windows()
    assert (win["val"][0] - win["train"][1]).days == 60
    assert (win["test"][0] - win["val"][1]).days == 60
    assert (dt.date(2026, 8, 31) - win["test"][1]).days == 60

    ds = generate_synthetic_fraud_dataset(n_rows=3200, start_date=dt.date(2025, 1, 1), end_date=dt.date(2026, 8, 31), seed=7)
    tx = splitter.assign_splits(ds["transactions"])
    report = run_data_unit_gate(tx, list(FRAUD_MODEL_V1_FEATURES), FEATURE_SCHEMA_HASH, FEATURE_SCHEMA_HASH)
    assert report["passed"], report["failed_checks"]

    # Duplicate keys must fail DataValidator
    dup_df = pd.concat([tx.iloc[:1], tx], ignore_index=True)
    v = DataValidator(features=list(FRAUD_MODEL_V1_FEATURES))
    v.validate(dup_df)
    with pytest.raises(ValueError, match="data checks failed"):
        v.raise_if_failed()


def test_gate2_mrm_17_file_evidence_pack_across_m01_to_m06_on_s3_emulator(tmp_path: Path) -> None:
    server = ThreadedMotoServer(ip_address="127.0.0.1", port=0)
    server.start()
    try:
        host, port = server._server.socket.getsockname()[:2]
        endpoint = f"http://{host}:{port}"
        s3_cfg = S3ClientConfig(endpoint_url=endpoint, verify_tls=False)

        portfolio = LocalPortfolioRunner(seed=42, n_rows=3600).run_all(tmp_path / "models")
        _, _, te_tx = portfolio["splits"]["tx"]
        _, _, te_ato = portfolio["splits"]["ato"]
        _, _, te_g = portfolio["splits"]["graph"]

        sc_gate = SupplyChainGate()
        key_dir = tmp_path / "cosign_keys"
        generate_ecdsa_keypair(key_dir)

        runner = MRMGateRunner(s3_bucket="velura-evidence-test", s3_config=s3_cfg)
        pack_dir = tmp_path / "evidence_packs"

        model_test_frames = {
            "M01": (te_tx, te_tx["is_fraud"].to_numpy(), portfolio["M01"].booster),
            "M02": (te_ato, te_ato["is_fraud"].to_numpy(), portfolio["M02"].model),
            "M03": (te_tx, te_tx["is_fraud"].to_numpy(), portfolio["M03"].pipeline),
            "M04": (te_tx, te_tx["is_fraud"].to_numpy(), portfolio["M04"].model),
            "M05": (te_g, te_g["is_ring_fraud"].to_numpy(), portfolio["M05"].model),
            "M06": (te_tx, te_tx["is_fraud"].to_numpy(), portfolio["M06"].platt_model),
        }

        for mid in ("M01", "M02", "M03", "M04", "M05", "M06"):
            res = portfolio[mid]
            df_te, y_te, native = model_test_frames[mid]
            if mid == "M01":
                from velura_modelops.models.m01_card_fraud_xgb import CardFraudXGBTrainer
                s_te = CardFraudXGBTrainer.predict_native(res.booster, df_te, res.feature_names)
            elif mid in ("M02", "M04"):
                s_te = res.model.predict_proba(df_te[res.feature_names].to_numpy(dtype="float32"))[:, 1]
            elif mid == "M03":
                from velura_modelops.models.m03_anomaly_isoforest import AnomalyIsoForestTrainer
                s_te = AnomalyIsoForestTrainer().predict_native(res.pipeline, df_te)
            elif mid == "M05":
                import torch

                from velura_modelops.models.m05_graph_fraud_gnn import build_bipartite_neighborhood_matrix
                x_g = build_bipartite_neighborhood_matrix(df_te, res.feature_names, res.mean, res.std)
                with torch.no_grad():
                    s_te = res.model(torch.from_numpy(x_g)).numpy()
            else:
                import numpy as np
                import onnxruntime as ort

                from velura_modelops.models.common import extract_onnx_positive_proba
                from velura_modelops.models.m01_card_fraud_xgb import CardFraudXGBTrainer
                from velura_modelops.models.m06_prob_calibrator import _safe_logit

                s1 = CardFraudXGBTrainer.predict_native(portfolio["M01"].booster, te_tx, portfolio["M01"].feature_names)
                s4 = portfolio["M04"].model.predict_proba(te_tx[portfolio["M04"].feature_names].to_numpy(dtype="float32"))[:, 1]
                s2_raw = portfolio["M02"].model.predict_proba(te_ato[portfolio["M02"].feature_names].to_numpy(dtype="float32"))[:, 1]
                s2 = np.clip(np.resize(s2_raw, len(te_tx)) * 0.2 + s1 * 0.8, 1e-6, 1.0 - 1e-6)
                x6 = np.column_stack([s1, s2, s4, _safe_logit(s1), te_tx["is_ecom"], te_tx["is_foreign"]]).astype(np.float32)
                sess = ort.InferenceSession(str(res.onnx_path), providers=["CPUExecutionProvider"])
                s_te = extract_onnx_positive_proba(sess.run(None, {sess.get_inputs()[0].name: x6}))
                df_te = pd.DataFrame(x6, columns=res.feature_names)
                df_te["channel"] = te_tx["channel"].to_numpy()
                df_te["currency"] = te_tx["currency"].to_numpy()
                df_te["region"] = te_tx["region"].to_numpy()

            sc_report = sc_gate.evaluate(
                image_ref=f"ghcr.io/velura/{res.model_name}:v1.0.0",
                artifact_dir=res.onnx_path.parent,
                key_dir=key_dir,
            )
            assert sc_report["passed"]

            pack = runner.generate_evidence_pack(
                model_id=mid,
                model_name=res.model_name,
                model_version="v1.0.0",
                feature_names=res.feature_names,
                feature_schema_hash=res.feature_schema_hash,
                y_test=y_te,
                s_test=s_te,
                thresholds=res.thresholds,
                metrics=res.metrics,
                test_df=df_te,
                native_model=native,
                onnx_max_abs_diff=res.onnx_max_abs_diff,
                onnx_nan_max_abs_diff=getattr(res, "onnx_nan_max_abs_diff", None),
                torchscript_max_abs_diff=getattr(res, "torchscript_max_abs_diff", None),
                latency_ms=res.latency_ms,
                supply_chain_report=sc_report,
                data_quality_report={"gate": "Gate_1", "passed": True},
                output_dir=pack_dir,
                git_commit="abc1234",
                upload_to_s3=True,
            )
            assert pack["verdict"]["passed"], f"{mid} verdict failed: {pack['verdict']}"
            local_files = {p.name for p in pack["pack_dir"].iterdir()}
            assert local_files == set(EVIDENCE_PACK_FILES)
            assert len(local_files) == 17
            assert (pack["pack_dir"] / "07_pr_roc_curves.png").read_bytes()[:4] == b"\x89PNG"
            assert (pack["pack_dir"] / "08_calibration_reliability_curve.png").read_bytes()[:4] == b"\x89PNG"

            s3_check = verify_evidence_pack_s3("velura-evidence-test", mid, "v1.0.0", s3_cfg)
            assert s3_check["all_17_present"]
            assert s3_check["verified_count"] == 16
            assert not s3_check["mismatches"]
    finally:
        server.stop()


def test_gate2_rejects_mrm_violations() -> None:
    bad = evaluate_mrm_rules(
        model_id="M01",
        metrics={"pr_auc": 0.90, "recall_at_1pct_fpr": 0.85},
        onnx_max_abs_diff=2e-4,  # exceeds 1e-5
        onnx_nan_max_abs_diff=0.0,
        torchscript_max_abs_diff=None,
        p95_latency_ms=10.0,
        subgroup_max_recall_gap=0.02,
        skew_diff=1e-6,  # exceeds 1e-9
        critical_high_cves=1,  # non-zero CVE
    )
    assert not bad["passed"]
    assert bad["verdict"] == "FAIL"


def test_gate3_supply_chain_rejects_cve_and_tampered_sig(tmp_path: Path) -> None:
    art = tmp_path / "art"
    art.mkdir()
    (art / "model.onnx").write_bytes(b"onnx-dummy-bytes")
    keys = tmp_path / "keys"
    gate = SupplyChainGate()

    ok = gate.evaluate(image_ref="ghcr.io/velura/m01:v1", artifact_dir=art, key_dir=keys)
    assert ok["passed"] and ok["signature_verified"] and ok["sbom_spdx_version"] == "SPDX-2.3"

    cve_fail = gate.evaluate(
        image_ref="ghcr.io/velura/m01:v1",
        artifact_dir=art,
        key_dir=keys,
        vuln_findings=[{"cve": "CVE-2026-0001", "severity": "CRITICAL"}],
    )
    assert not cve_fail["passed"] and cve_fail["critical_high_cves"] == 1

    sig_fail = gate.evaluate(
        image_ref="ghcr.io/velura/m01:v1",
        artifact_dir=art,
        key_dir=keys,
        tamper_signature=True,
    )
    assert not sig_fail["passed"] and not sig_fail["signature_verified"]


def test_gate4_human_approval_shadow_canary_and_sub_60s_auto_rollback(tmp_path: Path) -> None:
    bridge = GitOpsPromotionBridge(gitops_dir=tmp_path / "gitops")
    approval_path = tmp_path / "approval_record.json"
    verdict_path = tmp_path / "16_mrm_gate_verdict.json"
    verdict_path.write_text(json.dumps({"passed": True, "verdict": "PASS"}), encoding="utf-8")
    secret = "velura-mrm-hmac-secret"

    # Must block promotion without human approval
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
        approver_id="nguyen.mrm",
        approver_role="MRM_Lead",
        mrm_verdict_path=verdict_path,
        signing_secret=secret,
        out_path=approval_path,
    )

    sh = bridge.deploy_shadow(
        model_id="M01",
        champion_version="v1.0.0",
        candidate_version="v1.1.0",
        approval_path=approval_path,
        signing_secret=secret,
    )
    assert sh["shadow_mirror"] and bridge.read_weights() == (100, 0)

    healthy = {"error_rate": 0.001, "p95_latency_ms": 24.0, "fallback_rate": 0.002, "psi": 0.08}
    c10 = bridge.advance_canary(
        model_id="M01",
        champion_version="v1.0.0",
        candidate_version="v1.1.0",
        canary_weight=10,
        approval_path=approval_path,
        signing_secret=secret,
        telemetry=healthy,
    )
    assert not c10["rolled_back"] and bridge.read_weights() == (90, 10)

    c50 = bridge.advance_canary(
        model_id="M01",
        champion_version="v1.0.0",
        candidate_version="v1.1.0",
        canary_weight=50,
        approval_path=approval_path,
        signing_secret=secret,
        telemetry=healthy,
    )
    assert not c50["rolled_back"] and bridge.read_weights() == (50, 50)

    # SLO breach triggers Auto-Rollback < 60s reverting HTTPRoute weights to 100/0
    for breach_telemetry in (
        {"error_rate": 0.025, "p95_latency_ms": 25.0, "fallback_rate": 0.0, "psi": 0.05},
        {"error_rate": 0.0, "p95_latency_ms": 145.0, "fallback_rate": 0.0, "psi": 0.05},
        {"error_rate": 0.0, "p95_latency_ms": 20.0, "fallback_rate": 0.05, "psi": 0.05},
        {"error_rate": 0.0, "p95_latency_ms": 20.0, "fallback_rate": 0.0, "psi": 0.42},
    ):
        rb = bridge.advance_canary(
            model_id="M01",
            champion_version="v1.0.0",
            candidate_version="v1.1.0",
            canary_weight=100,
            approval_path=approval_path,
            signing_secret=secret,
            telemetry=breach_telemetry,
        )
        assert rb["rolled_back"] is True
        assert rb["within_60s_sla"] is True
        assert rb["rollback_elapsed_seconds"] < 60.0
        assert bridge.read_weights() == (100, 0)


def test_gitops_promotion_reconciles_m1_httproute_canary_and_rolls_back(tmp_path: Path) -> None:
    m1_hotpath = Path(__file__).resolve().parents[2] / "velura-platform-iac-gitops" / "k8s" / "risk-hotpath"
    assert m1_hotpath.exists()

    gitops_dir = tmp_path / "risk-hotpath"
    shutil.copytree(m1_hotpath, gitops_dir)

    bridge = GitOpsPromotionBridge(gitops_dir=gitops_dir)
    approval_path = tmp_path / "approval_record.json"
    verdict_path = tmp_path / "16_mrm_gate_verdict.json"
    verdict_path.write_text(json.dumps({"passed": True, "verdict": "PASS"}), encoding="utf-8")
    secret = "velura-gate4-m1-secret"
    create_approval_record(
        model_id="M01",
        model_version="v1.2.0",
        approver_id="mrm.lead",
        approver_role="MRM_Lead",
        mrm_verdict_path=verdict_path,
        signing_secret=secret,
        out_path=approval_path,
    )

    # Deploy Shadow & Canary 50%
    bridge.deploy_shadow(
        model_id="M01",
        champion_version="v1.0.0",
        candidate_version="v1.2.0",
        approval_path=approval_path,
        signing_secret=secret,
    )
    bridge.advance_canary(
        model_id="M01",
        champion_version="v1.0.0",
        candidate_version="v1.2.0",
        canary_weight=50,
        approval_path=approval_path,
        signing_secret=secret,
        telemetry={"error_rate": 0.001, "p95_latency_ms": 20.0, "fallback_rate": 0.001, "psi": 0.04},
    )
    assert bridge.read_weights() == (50, 50)

    # Trigger :8095 Alertmanager webhook auto-rollback
    webhook_app = create_promotion_webhook_app(bridge)
    client = TestClient(webhook_app)
    resp = client.post(
        "/v1/webhooks/alertmanager-rollback",
        json={
            "status": "firing",
            "alerts": [
                {
                    "status": "firing",
                    "labels": {"alertname": "VeluraCanaryLatencyHigh", "velura_action": "auto_rollback"},
                    "annotations": {"summary": "Canary P95 latency > 120ms"},
                }
            ],
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["rolled_back"] is True and body["within_60s_sla"] is True
    assert bridge.read_weights() == (100, 0)

    # Verify M1 canonical structure preserved across httproute-canary.yaml, scorer-deployments.yaml, kustomization.yaml
    route_docs = list(yaml.safe_load_all((gitops_dir / "httproute-canary.yaml").read_text(encoding="utf-8")))
    assert [d["kind"] for d in route_docs] == ["Gateway", "HTTPRoute"]
    httproute = route_docs[1]
    assert httproute["spec"]["parentRefs"] == [{"name": "velura-scorer-gateway", "namespace": "risk-hotpath"}]
    assert httproute["spec"]["rules"][0]["matches"][0]["path"]["value"] == "/v1/models"
    assert {r["name"]: r["weight"] for r in httproute["spec"]["rules"][0]["backendRefs"]} == {
        "velura-scorer-champion": 100,
        "velura-scorer-canary": 0,
    }

    dep_docs = list(yaml.safe_load_all((gitops_dir / "scorer-deployments.yaml").read_text(encoding="utf-8")))
    images = [
        d["spec"]["template"]["spec"]["containers"][0]["image"]
        for d in dep_docs
        if d.get("kind") == "Deployment"
    ]
    assert all(img.startswith("ghcr.io/royal2005-coder/kserve-onnx-scorer:") for img in images)

    kust = yaml.safe_load((gitops_dir / "kustomization.yaml").read_text(encoding="utf-8"))
    assert "httproute-canary.yaml" in kust["resources"]
    assert "scorer-deployments.yaml" in kust["resources"]

    local_bin = str(Path.home() / ".local" / "bin")
    kubeconform = shutil.which("kubeconform", path=f"{local_bin}:{os.environ.get('PATH', '')}")
    assert kubeconform is not None
    kc = subprocess.run(
        [
            kubeconform,
            "-strict",
            "-ignore-missing-schemas",
            str(gitops_dir / "httproute-canary.yaml"),
            str(gitops_dir / "scorer-deployments.yaml"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert kc.returncode == 0, kc.stdout + kc.stderr


def test_mrm_gate_non_us_east_1_bucket_creation(tmp_path: Path) -> None:
    server = ThreadedMotoServer(ip_address="127.0.0.1", port=0)
    server.start()
    try:
        host, port = server._server.socket.getsockname()[:2]
        endpoint = f"http://{host}:{port}"
        s3_cfg = S3ClientConfig(endpoint_url=endpoint, region_name="ap-southeast-1", verify_tls=False)

        portfolio = LocalPortfolioRunner(seed=42, n_rows=3600).run_all(tmp_path / "models")
        _, _, te_tx = portfolio["splits"]["tx"]
        m01 = portfolio["M01"]

        # Independent raw inputs + online snapshot skew audit check
        raw_df = pd.DataFrame(
            [
                {
                    "txn_count_30d": 10,
                    "distinct_merchants_30d": 4,
                    "avg_amount_90d": 500_000.0,
                    "std_amount_90d": 100_000.0,
                    "ecom_ratio_90d": 0.4,
                    "foreign_txn_ratio_90d": 0.0,
                    "dispute_count_180d": 0,
                    "auth_count_10m": 2,
                    "amount_sum_1h": 1_500_000,
                    "distinct_merchants_1h": 2,
                    "distinct_units_1h": 1,
                    "rt_ts": pd.Timestamp("2026-06-01T03:55:00Z"),
                    "stats_ts": pd.Timestamp("2026-05-31T04:00:00Z"),
                    "card_issue_ts": pd.Timestamp("2025-01-01T00:00:00Z"),
                    "first_seen_ts": pd.NaT,
                    "amount_vnd": 1_200_000,
                    "channel": "ecom",
                    "currency": "VND",
                    "auth_method": "3ds_otp",
                    "request_ts": pd.Timestamp("2026-06-01T04:00:00Z"),
                }
            ]
        )
        expected_offline = compute_fraud_request_features_df(raw_df).iloc[0].to_dict()
        online_snap = canonical_feature_snapshot_json(expected_offline, m01.feature_names)

        from velura_modelops.models.m01_card_fraud_xgb import CardFraudXGBTrainer

        s_te = CardFraudXGBTrainer.predict_native(m01.booster, te_tx, m01.feature_names)
        key_dir = tmp_path / "cosign"
        sc_report = SupplyChainGate().evaluate(
            image_ref="ghcr.io/royal2005-coder/kserve-onnx-scorer:v1.0.0",
            artifact_dir=m01.onnx_path.parent,
            key_dir=key_dir,
            use_cosign_cli=True,
        )
        assert sc_report["passed"] is True and sc_report["cosign_mode"] == "cosign-cli"

        runner = MRMGateRunner(s3_bucket="velura-ap-southeast-1-evidence", s3_config=s3_cfg)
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
            online_snapshot=online_snap,
            online_schema_hash=FEATURE_SCHEMA_HASH,
            raw_inputs_df=raw_df,
            upload_to_s3=True,
        )
        assert pack["verdict"]["passed"] is True

        # Delete one file from S3 and verify verify_evidence_pack_s3 reports missing gracefully
        s3 = build_s3_client(s3_cfg)
        s3.delete_object(Bucket="velura-ap-southeast-1-evidence", Key="evidence-packs/M01/v1.0.0/01_model_card.md")
        check = verify_evidence_pack_s3("velura-ap-southeast-1-evidence", "M01", "v1.0.0", s3_cfg)
        assert check["all_17_present"] is False
        assert "01_model_card.md" in check["missing"]

        # Fail-closed Trivy check when CLI fails / non-existent dir without fallback
        res_fail = scan_cves_trivy(tmp_path / "does_not_exist_dir", allow_offline_bom_fallback=False)
        assert res_fail["passed"] is False
    finally:
        server.stop()
