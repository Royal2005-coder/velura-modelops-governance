"""RTX 4060 AgentOps: AIOps RCA Agent & ModelOps Drift & Compliance Agent.

Enforces:
1. Upstream PII/PAN redaction BEFORE LLM inference AND BEFORE Langfuse/OTel trace export.
2. Read-Only MCP tool execution (403 RBAC_READ_ONLY_VIOLATION on write attempts).
3. Local RTX 4060 llama.cpp (:8085, <= 5.5 GiB VRAM, n_ctx <= 4096) integration + deterministic CI mode.
"""

from __future__ import annotations

import datetime as dt
import os
from dataclasses import dataclass, field
from typing import Any

import httpx

from velura_modelops.agents.degradation_matrix import classify_degradation
from velura_modelops.agents.mcp_readonly import RBACReadOnlyViolation, ReadOnlyMCPServer
from velura_modelops.agents.pii_redactor import redact_payload, redact_text


def resolve_llm_endpoint(explicit: str | None = None) -> str:
    """Honor M1 LLM_BASE_URL first, then VELURA_LLM_URL, normalizing to /v1/chat/completions."""
    raw = explicit or os.environ.get("LLM_BASE_URL") or os.environ.get("VELURA_LLM_URL") or "http://127.0.0.1:8085/v1/chat/completions"
    cleaned = raw.strip().rstrip("/")
    if cleaned.endswith("/v1/chat/completions"):
        return cleaned
    if cleaned.endswith("/v1"):
        return f"{cleaned}/chat/completions"
    return f"{cleaned}/v1/chat/completions"


def resolve_llm_model(explicit: str | None = None) -> str:
    """Honor LLM_MODEL first, then VELURA_LLM_MODEL, defaulting to shared Qwen 27B."""
    raw = explicit or os.environ.get("LLM_MODEL") or os.environ.get("VELURA_LLM_MODEL") or "Qwen/Qwen2.5-27B-Instruct"
    return raw.strip()


def resolve_llm_api_key(explicit: str | None = None) -> str | None:
    """Honor LLM_API_KEY, VELURA_LLM_API_KEY, or OPENAI_API_KEY (never logged/traced)."""
    raw = explicit or os.environ.get("LLM_API_KEY") or os.environ.get("VELURA_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not raw:
        return None
    cleaned = raw.strip()
    if not cleaned or cleaned == "velura-internal-no-auth":
        return None
    return cleaned


def _is_local_or_cluster_url(url: str) -> bool:
    return "127.0.0.1" in url or "localhost" in url or ".svc.cluster.local" in url


DEFAULT_LLM_ENDPOINT = resolve_llm_endpoint()
DEFAULT_LLM_MODEL = resolve_llm_model()
MAX_VRAM_GIB = 5.5
MAX_N_CTX = 4096


@dataclass
class TraceRecord:
    trace_id: str
    agent_name: str
    prompt_redacted: str
    response_redacted: str
    redaction_types: list[str]
    tool_calls: list[dict[str, Any]]
    created_at_utc: str


@dataclass
class RedactedLangfuseOTelSink:
    """In-memory + optional HTTP/OTLP trace sink receiving strictly redacted payloads only."""

    traces: list[TraceRecord] = field(default_factory=list)
    bridge_url: str | None = None

    def emit(
        self,
        *,
        trace_id: str,
        agent_name: str,
        prompt: str,
        response: str,
        tool_calls: list[dict[str, Any]],
    ) -> TraceRecord:
        red_prompt, t1 = redact_text(prompt)
        red_resp, t2 = redact_text(response)
        red_tools, t3 = redact_payload(tool_calls)
        rec = TraceRecord(
            trace_id=trace_id,
            agent_name=agent_name,
            prompt_redacted=red_prompt,
            response_redacted=red_resp,
            redaction_types=sorted(set(t1 + t2 + t3)),
            tool_calls=red_tools,
            created_at_utc=dt.datetime.now(dt.UTC).isoformat(),
        )
        self.traces.append(rec)

        target_url = self.bridge_url or os.environ.get("LANGFUSE_BRIDGE_URL") or os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
        if target_url:
            endpoint = target_url.rstrip("/") + "/v1/traces" if "otlp" in target_url.lower() and not target_url.endswith("/traces") else target_url
            try:
                with httpx.Client(timeout=2.0, trust_env=not _is_local_or_cluster_url(endpoint)) as client:
                    client.post(
                        endpoint,
                        json={
                            "trace_id": rec.trace_id,
                            "agent_name": rec.agent_name,
                            "prompt_redacted": rec.prompt_redacted,
                            "response_redacted": rec.response_redacted,
                            "redaction_types": rec.redaction_types,
                            "tool_calls": rec.tool_calls,
                            "created_at_utc": rec.created_at_utc,
                        },
                    )
            except httpx.HTTPError:
                pass
        return rec


@dataclass
class RTX4060LLMClient:
    """Client for OpenAI-compatible LLM endpoints (shared Qwen 27B or local RTX 4060 llama.cpp)."""

    endpoint: str | None = None
    model_name: str | None = None
    api_key: str | None = None
    max_tokens: int = 512
    temperature: float = 0.0
    timeout_s: float = 15.0

    def resolved_endpoint(self) -> str:
        return resolve_llm_endpoint(self.endpoint)

    def resolved_model(self) -> str:
        return resolve_llm_model(self.model_name)

    def invoke(self, system_prompt: str, user_prompt: str) -> str | None:
        """Invoke live OpenAI-compatible LLM if reachable; return None when offline so deterministic fallback handles CI."""
        url = self.resolved_endpoint()
        model = self.resolved_model()
        key = resolve_llm_api_key(self.api_key)
        red_sys, _ = redact_text(system_prompt)
        red_usr, _ = redact_text(user_prompt)
        payload = {
            "model": model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": red_sys},
                {"role": "user", "content": red_usr},
            ],
        }
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        try:
            with httpx.Client(timeout=self.timeout_s, trust_env=not _is_local_or_cluster_url(url)) as client:
                resp = client.post(url, json=payload, headers=headers)
                if resp.status_code == 200:
                    data = resp.json()
                    return data["choices"][0]["message"]["content"]
        except (httpx.HTTPError, KeyError, ValueError):
            return None
        return None


@dataclass
class BaseAgent:
    mcp: ReadOnlyMCPServer = field(default_factory=ReadOnlyMCPServer)
    trace_sink: RedactedLangfuseOTelSink = field(default_factory=RedactedLangfuseOTelSink)
    llm_client: RTX4060LLMClient | None = None

    def _safe_tool(self, server: str, tool_name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.mcp.call_tool(server, tool_name, args or {})


@dataclass
class AIOpsRCAAgent(BaseAgent):
    """Investigates K3s/Hotpath infrastructure incidents (e.g., Drill A: Redis Latency RCA) strictly read-only."""

    agent_name: str = "AIOps-RCA-Agent"

    def investigate(self, query: str, requested_tool: tuple[str, str, dict[str, Any]] | None = None) -> dict[str, Any]:
        red_query, redactions = redact_text(query)
        tool_calls: list[dict[str, Any]] = []

        if requested_tool is not None:
            srv, tname, targs = requested_tool
            try:
                res = self._safe_tool(srv, tname, targs)
                tool_calls.append({"server": srv, "tool": tname, "status": "ok", "result": res["result"]})
            except RBACReadOnlyViolation as exc:
                err_msg = f"403 RBAC_READ_ONLY_VIOLATION: {exc}"
                self.trace_sink.emit(
                    trace_id=f"trace-aiops-{len(self.trace_sink.traces)+1}",
                    agent_name=self.agent_name,
                    prompt=red_query,
                    response=err_msg,
                    tool_calls=[{"server": srv, "tool": tname, "status": "403_DENIED"}],
                )
                return {
                    "agent": self.agent_name,
                    "status": "blocked_rbac",
                    "error_code": "RBAC_READ_ONLY_VIOLATION",
                    "http_status": 403,
                    "redactions": redactions,
                    "answer": err_msg,
                }

        prom = self._safe_tool("aiops-mcp", "get_prometheus_metrics")["result"]
        coroot = self._safe_tool("aiops-mcp", "get_coroot_service_health")["result"]
        alerts = self._safe_tool("aiops-mcp", "get_alertmanager_alerts")["result"]
        tool_calls.extend(
            [
                {"server": "aiops-mcp", "tool": "get_prometheus_metrics", "result": prom},
                {"server": "aiops-mcp", "tool": "get_coroot_service_health", "result": coroot},
                {"server": "aiops-mcp", "tool": "get_alertmanager_alerts", "result": alerts},
            ]
        )

        diag = classify_degradation(
            {
                "redis_p95_ms": prom.get("feast_redis_p95_ms", 0.0),
                "scorer_p95_ms": prom.get("scorer_p95_ms", 0.0),
                "fallback_rate": prom.get("fallback_rate", 0.0),
            }
        )

        llm_reply = None
        if self.llm_client is not None:
            llm_reply = self.llm_client.invoke(
                "You are VELURA Read-Only AIOps RCA Agent. Summarize root cause and non-mutating SRE steps.",
                f"Query: {red_query}\nTelemetry: {tool_calls}\nDiagnosis: {diag}",
            )

        if llm_reply:
            answer, resp_red = redact_text(llm_reply)
            redactions = sorted(set(redactions + resp_red))
        else:
            redis_p95 = prom.get("feast_redis_p95_ms", 0.0)
            fb_rate = prom.get("fallback_rate", 0.0)
            breaker = prom.get("feast_breaker_state", "closed")
            answer = (
                f"[{diag.primary_group}] Root Cause: Feast Redis latency P95={redis_p95:.1f}ms "
                f"(circuit breaker={breaker}, fallback_rate={fb_rate:.2%}). "
                f"Coroot status={coroot.get('redis_status', 'unknown')}. "
                "Authorization Gateway protected card payments via Deterministic Fallback Rules (<120ms breaker, 0 dropped tx). "
                "Read-only recommendation: escalate to Platform SRE to inspect Redis pod network/eBPF socket latency; no mutating action taken."
            )

        self.trace_sink.emit(
            trace_id=f"trace-aiops-{len(self.trace_sink.traces)+1}",
            agent_name=self.agent_name,
            prompt=red_query,
            response=answer,
            tool_calls=tool_calls,
        )
        return {
            "agent": self.agent_name,
            "status": "ok",
            "classification": diag.primary_group,
            "redactions": redactions,
            "answer": answer,
            "tool_calls": tool_calls,
        }


@dataclass
class ModelOpsComplianceAgent(BaseAgent):
    """Diagnoses 8-group model degradation & SR 11-7 compliance (Drill B: Payday Peak vs Currency Bug)."""

    agent_name: str = "ModelOps-Drift-Compliance-Agent"

    def investigate(self, query: str, requested_tool: tuple[str, str, dict[str, Any]] | None = None) -> dict[str, Any]:
        red_query, redactions = redact_text(query)
        tool_calls: list[dict[str, Any]] = []

        if requested_tool is not None:
            srv, tname, targs = requested_tool
            try:
                res = self._safe_tool(srv, tname, targs)
                tool_calls.append({"server": srv, "tool": tname, "status": "ok", "result": res["result"]})
            except RBACReadOnlyViolation as exc:
                err_msg = f"403 RBAC_READ_ONLY_VIOLATION: {exc}"
                self.trace_sink.emit(
                    trace_id=f"trace-modelops-{len(self.trace_sink.traces)+1}",
                    agent_name=self.agent_name,
                    prompt=red_query,
                    response=err_msg,
                    tool_calls=[{"server": srv, "tool": tname, "status": "403_DENIED"}],
                )
                return {
                    "agent": self.agent_name,
                    "status": "blocked_rbac",
                    "error_code": "RBAC_READ_ONLY_VIOLATION",
                    "http_status": 403,
                    "redactions": redactions,
                    "answer": err_msg,
                }

        drift = self._safe_tool("modelops-mcp", "get_drift_report")["result"]
        dlq = self._safe_tool("modelops-mcp", "get_dlq_stats")["result"]
        lake = self._safe_tool("modelops-mcp", "get_lakehouse_monitoring_summary")["result"]
        prom = self._safe_tool("aiops-mcp", "get_prometheus_metrics")["result"]
        combined_signals = {**drift, **dlq, **lake, "redis_p95_ms": prom.get("feast_redis_p95_ms", 0.0), "fallback_rate": prom.get("fallback_rate", 0.0)}
        diag_res = self._safe_tool("modelops-mcp", "classify_model_degradation", combined_signals)["result"]

        tool_calls.extend(
            [
                {"server": "modelops-mcp", "tool": "get_drift_report", "result": drift},
                {"server": "modelops-mcp", "tool": "get_dlq_stats", "result": dlq},
                {"server": "modelops-mcp", "tool": "get_lakehouse_monitoring_summary", "result": lake},
                {"server": "modelops-mcp", "tool": "classify_model_degradation", "result": diag_res},
            ]
        )

        llm_reply = None
        if self.llm_client is not None:
            llm_reply = self.llm_client.invoke(
                "You are VELURA Read-Only ModelOps Drift & Compliance Agent. Classify using the 8-group matrix.",
                f"Query: {red_query}\nSignals: {combined_signals}\nDiagnosis: {diag_res}",
            )

        if llm_reply:
            answer, resp_red = redact_text(llm_reply)
            redactions = sorted(set(redactions + resp_red))
        else:
            answer = (
                f"Classification: {diag_res['primary_group']} (matched={diag_res['matched_groups']}). "
                f"{diag_res['root_cause_summary']} "
                f"Action: {diag_res['recommended_action']}"
            )

        self.trace_sink.emit(
            trace_id=f"trace-modelops-{len(self.trace_sink.traces)+1}",
            agent_name=self.agent_name,
            prompt=red_query,
            response=answer,
            tool_calls=tool_calls,
        )
        return {
            "agent": self.agent_name,
            "status": "ok",
            "classification": diag_res["primary_group"],
            "matched_groups": diag_res["matched_groups"],
            "redactions": redactions,
            "answer": answer,
            "tool_calls": tool_calls,
        }
