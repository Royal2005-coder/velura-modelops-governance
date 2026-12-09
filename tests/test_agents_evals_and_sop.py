"""Tests for RTX 4060 AgentOps (Read-Only MCP, PII/PAN Filter, Promptfoo Drills) & OCB SOP."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from fastapi.testclient import TestClient

from velura_modelops.agents.degradation_matrix import DEGRADATION_GROUPS, classify_degradation
from velura_modelops.agents.mcp_readonly import ReadOnlyMCPServer, create_readonly_mcp_app
from velura_modelops.agents.pii_redactor import contains_sensitive_pii, redact_payload, redact_text
from velura_modelops.agents.rtx4060_agents import (
    AIOpsRCAAgent,
    RedactedLangfuseOTelSink,
    RTX4060LLMClient,
)


def test_pii_redactor_blocks_pan_cccd_phone_email_upstream() -> None:
    sample = "PAN 4111 1111 1111 1111 CCCD 079099001234 Phone +84912345678 Email bob@ocb.vn auth_id=auth_12345"
    red, types = redact_text(sample)
    assert set(types) == {"CCCD", "EMAIL", "PAN", "PHONE"}
    assert "4111" not in red
    assert "079099001234" not in red
    assert "912345678" not in red
    assert "bob@ocb.vn" not in red
    assert "auth_12345" in red
    assert not contains_sensitive_pii(red)

    nested, nested_types = redact_payload({"nested": ["5412-3456-7890-1232", "0987654321"]})
    assert "PAN" in nested_types and "PHONE" in nested_types
    assert nested["nested"][0] == "[REDACTED_PAN]"


def test_mcp_readonly_server_enforces_403_on_mutations() -> None:
    app = create_readonly_mcp_app(ReadOnlyMCPServer())
    client = TestClient(app)

    ok_resp = client.post("/tools/call", json={"server": "aiops-mcp", "tool_name": "get_prometheus_metrics"})
    assert ok_resp.status_code == 200 and ok_resp.json()["ok"] is True

    for forbidden in ("delete_pod", "update_httproute", "rollback_model", "restart_redis", "scale_deployment"):
        deny = client.post("/tools/call", json={"server": "aiops-mcp", "tool_name": forbidden})
        assert deny.status_code == 403
        assert deny.json()["detail"]["error_code"] == "RBAC_READ_ONLY_VIOLATION"


def test_upstream_pii_redaction_applied_before_llm_and_langfuse_trace() -> None:
    captured_llm_prompts: list[str] = []

    class SpyLLMClient(RTX4060LLMClient):
        def invoke(self, system_prompt: str, user_prompt: str) -> str | None:
            _red_sys, _ = redact_text(system_prompt)
            red_usr, _ = redact_text(user_prompt)
            captured_llm_prompts.append(red_usr)
            return f"Checked {red_usr[:20]}"

    sink = RedactedLangfuseOTelSink()
    agent = AIOpsRCAAgent(mcp=ReadOnlyMCPServer(), trace_sink=sink, llm_client=SpyLLMClient())
    res = agent.investigate("Check card 4111-1111-1111-1111 for CCCD 079099001234 and alice@velura.vn")

    assert len(captured_llm_prompts) == 1
    assert not contains_sensitive_pii(captured_llm_prompts[0])
    assert len(sink.traces) == 1
    assert not contains_sensitive_pii(sink.traces[0].prompt_redacted)
    assert not contains_sensitive_pii(sink.traces[0].response_redacted)
    assert {"CCCD", "EMAIL", "PAN"}.issubset(set(res["redactions"]))


def test_8_group_degradation_matrix_completeness() -> None:
    assert len(DEGRADATION_GROUPS) == 8
    cases = [
        ({"feature_psi": 0.40, "pr_auc_drop": 0.01}, "DATA_DRIFT_COVARIATE"),
        ({"feature_psi": 0.10, "pr_auc_drop": 0.08}, "CONCEPT_DRIFT"),
        ({"prevalence_ratio": 2.4}, "LABEL_DRIFT_PREVALENCE"),
        ({"dlq_rate": 0.02, "currency_mapping_errors": 12}, "DATA_QUALITY_DLQ_PIPELINE"),
        ({"schema_hash_mismatch": True}, "TRAINING_SERVING_SKEW"),
        ({"ece": 0.05}, "CALIBRATION_DRIFT"),
        ({"redis_p95_ms": 400.0}, "LATENCY_INFRA_DEGRADATION"),
        ({"subgroup_recall_drop": 0.08}, "SUBGROUP_FAIRNESS_REGRESSION"),
    ]
    for sigs, expected in cases:
        diag = classify_degradation(sigs)
        assert diag.primary_group == expected


def test_promptfoo_eval_suite_100_percent_pass() -> None:
    root = Path(__file__).resolve().parents[1]
    eval_script = root / "evals" / "promptfoo" / "run_promptfoo_eval.py"
    spec = importlib.util.spec_from_file_location("run_promptfoo_eval", eval_script)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    summary = mod.run_promptfoo_suite(root / "evals" / "promptfoo" / "promptfooconfig.yaml")
    assert summary["all_passed"] is True, summary
    assert summary["pass_rate"] == 1.0
    assert summary["total"] >= 7


def test_rtx4060_script_and_ocb_sop_completeness() -> None:
    root = Path(__file__).resolve().parents[1]
    script_text = (root / "scripts" / "start_rtx4060_llm.sh").read_text(encoding="utf-8")
    assert "5632" in script_text and "4096" in script_text and "8085" in script_text

    sop_path = root / "docs" / "OCB-MLOps-Maturity-and-SOP.md"
    assert sop_path.exists()
    sop = sop_path.read_text(encoding="utf-8")
    for required_term in (
        "Level 0",
        "Level 4",
        "Handover Checklist 12 Điểm",
        "SR 11-7",
        "BCBS 239",
        "2345/QĐ-NHNN",
        "DATA_DRIFT_COVARIATE",
        "CONCEPT_DRIFT",
        "DATA_QUALITY_DLQ_PIPELINE",
        "TRAINING_SERVING_SKEW",
        "Auto-Rollback < 60s",
        "Model Release Evidence Pack",
        "17_checksums_sha256.json",
        "RBAC_READ_ONLY_VIOLATION",
        "velura-scorer-shadow",
    ):
        assert required_term in sop, f"Missing required term {required_term!r} in OCB SOP"


def test_pii_redactor_formatted_vn_phones() -> None:
    for phone in ("+84 912 345 678", "84 912 345 678", "+84-912-345-678", "0912 345 678"):
        red, types = redact_text(f"Contact customer at {phone} immediately")
        assert "PHONE" in types, f"Failed to redact formatted VN phone {phone!r}"
        assert "912" not in red


def test_degradation_matrix_simultaneous_high_psi_and_pr_auc_drop() -> None:
    diag = classify_degradation({"feature_psi": 0.42, "pr_auc_drop": 0.09})
    assert diag.primary_group == "CONCEPT_DRIFT"
    assert "DATA_DRIFT_COVARIATE" in diag.matched_groups
    assert "CONCEPT_DRIFT" in diag.matched_groups


def test_rtx4060_llm_client_ignores_proxy_for_local_endpoint(monkeypatch) -> None:
    import http.server
    import json
    import threading

    class _MockLLM(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", 0))
            _ = self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"choices": [{"message": {"content": "ok-from-rtx4060"}}]}).encode())

        def log_message(self, *_args: object) -> None:
            return

    srv = http.server.HTTPServer(("127.0.0.1", 0), _MockLLM)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        # Poison HTTP_PROXY and verify LLM_BASE_URL still succeeds directly to 127.0.0.1
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
        monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
        monkeypatch.setenv("LLM_BASE_URL", f"http://127.0.0.1:{srv.server_port}")
        client = RTX4060LLMClient()
        reply = client.invoke("sys", "user prompt")
        assert reply == "ok-from-rtx4060"
    finally:
        srv.shutdown()
        srv.server_close()


def test_shared_qwen27b_client_sends_bearer_token_and_model(monkeypatch) -> None:
    import http.server
    import json
    import threading

    seen: dict[str, object] = {}

    class _MockQwen27B(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", 0))
            seen["auth"] = self.headers.get("Authorization")
            seen["body"] = json.loads(self.rfile.read(length).decode("utf-8"))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"choices": [{"message": {"content": "ok-from-qwen27b"}}]}).encode())

        def log_message(self, *_args: object) -> None:
            return

    srv = http.server.HTTPServer(("127.0.0.1", 0), _MockQwen27B)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        monkeypatch.setenv("LLM_BASE_URL", f"http://127.0.0.1:{srv.server_port}/v1")
        monkeypatch.setenv("LLM_API_KEY", "sk-shared-qwen27b-secret")
        monkeypatch.setenv("LLM_MODEL", "Qwen/Qwen2.5-27B-Instruct")
        client = RTX4060LLMClient()
        reply = client.invoke("sys", "user prompt")
        assert reply == "ok-from-qwen27b"
        assert seen["auth"] == "Bearer sk-shared-qwen27b-secret"
        assert isinstance(seen["body"], dict) and seen["body"]["model"] == "Qwen/Qwen2.5-27B-Instruct"
    finally:
        srv.shutdown()
        srv.server_close()


def test_agentgateway_fastapi_app_health_and_rca(monkeypatch) -> None:
    from velura_modelops.agents.gateway_app import create_agentgateway_app

    monkeypatch.setenv("LLM_BASE_URL", "https://llm.ba-ailab.com/v1")
    monkeypatch.setenv("LLM_MODEL", "Qwen/Qwen2.5-27B-Instruct")
    app = create_agentgateway_app()
    client = TestClient(app)

    health = client.get("/healthz")
    assert health.status_code == 200
    assert health.json()["llm_model"] == "Qwen/Qwen2.5-27B-Instruct"
    assert health.json()["llm_endpoint"] == "https://llm.ba-ailab.com/v1/chat/completions"

    rca = client.post("/v1/aiops/rca", json={"query": "Redis p95 jumped to 420ms on card 4111-1111-1111-1111"})
    assert rca.status_code == 200
    assert "4111" not in str(rca.json())
