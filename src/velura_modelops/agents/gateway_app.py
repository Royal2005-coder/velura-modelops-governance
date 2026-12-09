"""HTTP FastAPI gateway exposing VELURA AgentOps (AIOps RCA & ModelOps Compliance) backed by shared Qwen 27B."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

from velura_modelops.agents.mcp_readonly import ReadOnlyMCPServer
from velura_modelops.agents.rtx4060_agents import (
    AIOpsRCAAgent,
    ModelOpsComplianceAgent,
    RedactedLangfuseOTelSink,
    RTX4060LLMClient,
)


class RcaRequest(BaseModel):
    query: str = Field(..., min_length=1)


class DriftDiagnoseRequest(BaseModel):
    signals: dict[str, Any]
    context_note: str = ""


def create_agentgateway_app() -> FastAPI:
    """Create the production AgentGateway FastAPI app with upstream PII redaction and shared Qwen 27B client."""
    app = FastAPI(title="VELURA AgentGateway (Shared Qwen 27B)", version="1.0.0")
    llm_client = RTX4060LLMClient()
    mcp = ReadOnlyMCPServer()
    sink = RedactedLangfuseOTelSink()
    aiops_agent = AIOpsRCAAgent(mcp=mcp, trace_sink=sink, llm_client=llm_client)
    modelops_agent = ModelOpsComplianceAgent(mcp=mcp, trace_sink=sink, llm_client=llm_client)

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {
            "status": "ok",
            "llm_endpoint": llm_client.resolved_endpoint(),
            "llm_model": llm_client.resolved_model(),
            "pii_redaction": "strict-upstream",
        }

    @app.post("/v1/aiops/rca")
    def aiops_rca(req: RcaRequest) -> dict[str, Any]:
        return aiops_agent.investigate(req.query)

    @app.post("/v1/modelops/diagnose")
    def modelops_diagnose(req: DriftDiagnoseRequest) -> dict[str, Any]:
        return modelops_agent.diagnose_drift(req.signals, context_note=req.context_note)

    return app
