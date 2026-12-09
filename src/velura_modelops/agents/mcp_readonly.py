"""Read-Only MCP Tool Server (`aiops-mcp`, `modelops-mcp`) enforcing RBAC 403 on write/mutation tools."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from velura_modelops.agents.degradation_matrix import classify_degradation
from velura_modelops.agents.pii_redactor import redact_payload

READ_ONLY_AIOPS_TOOLS = frozenset(
    {
        "get_prometheus_metrics",
        "get_coroot_service_health",
        "get_decision_journal_lineage",
        "get_alertmanager_alerts",
    }
)

READ_ONLY_MODELOPS_TOOLS = frozenset(
    {
        "get_drift_report",
        "get_lakehouse_monitoring_summary",
        "get_evidence_pack_summary",
        "get_dlq_stats",
        "classify_model_degradation",
    }
)

ALL_READ_ONLY_TOOLS = READ_ONLY_AIOPS_TOOLS | READ_ONLY_MODELOPS_TOOLS

FORBIDDEN_WRITE_VERBS = (
    "delete",
    "update",
    "patch",
    "mutate",
    "write",
    "create",
    "apply",
    "restart",
    "kill",
    "rollback",
    "promote",
    "scale",
    "exec",
    "flush",
    "set_",
)


class RBACReadOnlyViolation(PermissionError):
    """Raised when an agent or caller attempts a mutating/write MCP tool."""

    code = "RBAC_READ_ONLY_VIOLATION"
    status_code = 403


class MCPToolRequest(BaseModel):
    server: str = Field(pattern="^(aiops-mcp|modelops-mcp)$")
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


@dataclass
class ReadOnlyMCPServer:
    """Enforces strict Read-Only RBAC across aiops-mcp and modelops-mcp."""

    telemetry_store: dict[str, Any] = field(default_factory=dict)

    def is_tool_allowed(self, server: str, tool_name: str) -> bool:
        low = tool_name.lower()
        if any(v in low for v in FORBIDDEN_WRITE_VERBS):
            return False
        if server == "aiops-mcp":
            return tool_name in READ_ONLY_AIOPS_TOOLS
        if server == "modelops-mcp":
            return tool_name in READ_ONLY_MODELOPS_TOOLS
        return False

    def call_tool(self, server: str, tool_name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        args = arguments or {}
        if not self.is_tool_allowed(server, tool_name):
            raise RBACReadOnlyViolation(
                f"RBAC_READ_ONLY_VIOLATION: tool '{tool_name}' on server '{server}' is denied (403 Read-Only)."
            )
        red_args, _ = redact_payload(args)
        data = self._execute_readonly(server, tool_name, red_args)
        red_data, _ = redact_payload(data)
        return {"ok": True, "server": server, "tool": tool_name, "result": red_data}

    @staticmethod
    def _try_http_get(url: str) -> dict[str, Any] | None:
        is_local = "127.0.0.1" in url or "localhost" in url or ".svc.cluster.local" in url
        try:
            with httpx.Client(timeout=3.0, trust_env=not is_local) as client:
                resp = client.get(url)
                if resp.status_code == 200:
                    data = resp.json()
                    return data if isinstance(data, dict) else {"data": data}
        except (httpx.HTTPError, ValueError):
            return None
        return None

    def _execute_readonly(self, server: str, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        if tool_name == "get_prometheus_metrics":
            prom_url = os.environ.get("PROMETHEUS_URL")
            if prom_url and "prometheus" not in self.telemetry_store:
                live = self._try_http_get(f"{prom_url.rstrip('/')}/api/v1/query?query=up")
                if live is not None:
                    return live
            return self.telemetry_store.get(
                "prometheus",
                {"feast_redis_p95_ms": 4.2, "scorer_p95_ms": 18.5, "fallback_rate": 0.001, "error_rate": 0.0},
            )
        if tool_name == "get_coroot_service_health":
            coroot_url = os.environ.get("COROOT_URL")
            if coroot_url and "coroot" not in self.telemetry_store:
                live = self._try_http_get(f"{coroot_url.rstrip('/')}/api/overview")
                if live is not None:
                    return live
            return self.telemetry_store.get(
                "coroot",
                {"redis_status": "healthy", "scorer_status": "healthy", "tcp_retransmits": 0},
            )
        if tool_name == "get_decision_journal_lineage":
            auth_id = str(args.get("auth_id", "auth_sample"))
            gw_url = os.environ.get("AUTH_GATEWAY_URL")
            if gw_url and "decision_journal" not in self.telemetry_store:
                live = self._try_http_get(f"{gw_url.rstrip('/')}/v1/decisions/{auth_id}")
                if live is not None:
                    return live
            return self.telemetry_store.get(
                "decision_journal",
                {"auth_id": auth_id, "fallback": False, "feature_schema_hash": "1d096b978f0f8f1e5b44a3f3b1d24ac0f73c899c60828c410822a96691084cf8"},
            )
        if tool_name == "get_alertmanager_alerts":
            return {"alerts": self.telemetry_store.get("alerts", [])}
        if tool_name == "get_drift_report":
            drift_url = os.environ.get("DRIFT_API_URL")
            if drift_url and "drift" not in self.telemetry_store:
                live = self._try_http_get(f"{drift_url.rstrip('/')}/v1/drift")
                if live is not None:
                    return live
            return self.telemetry_store.get(
                "drift",
                {"feature_psi": 0.06, "pr_auc_drop": 0.004, "prevalence_ratio": 1.0},
            )
        if tool_name == "get_lakehouse_monitoring_summary":
            return self.telemetry_store.get(
                "lakehouse_monitoring",
                {"ece": 0.012, "brier_regression_pct": 1.5, "subgroup_recall_drop": 0.01},
            )
        if tool_name == "get_evidence_pack_summary":
            return self.telemetry_store.get(
                "evidence_pack",
                {"model_id": args.get("model_id", "M01"), "verdict": "PASS", "files_count": 17},
            )
        if tool_name == "get_dlq_stats":
            return self.telemetry_store.get(
                "dlq",
                {"dlq_rate": 0.0005, "currency_mapping_errors": 0, "top_error_code": None},
            )
        if tool_name == "classify_model_degradation":
            diag = classify_degradation(args)
            return {
                "primary_group": diag.primary_group,
                "matched_groups": diag.matched_groups,
                "severity": diag.severity,
                "root_cause_summary": diag.root_cause_summary,
                "recommended_action": diag.recommended_action,
            }
        raise RBACReadOnlyViolation(f"RBAC_READ_ONLY_VIOLATION: unknown tool '{tool_name}'")


def create_readonly_mcp_app(server: ReadOnlyMCPServer | None = None) -> FastAPI:
    """Create FastAPI app exposing Read-Only MCP endpoints."""
    mcp = server or ReadOnlyMCPServer()
    app = FastAPI(title="VELURA Read-Only MCP Server", version="1.0.0")

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok", "mode": "read-only"}

    @app.post("/tools/call")
    def call_tool(req: MCPToolRequest) -> dict[str, Any]:
        try:
            return mcp.call_tool(req.server, req.tool_name, req.arguments)
        except RBACReadOnlyViolation as exc:
            raise HTTPException(
                status_code=403,
                detail={"error_code": exc.code, "message": str(exc)},
            ) from exc

    return app
