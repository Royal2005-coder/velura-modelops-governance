"""Langfuse Bridge (`langfuse-bridge` image, port 8080).

Receives AgentOps traces from ``RedactedLangfuseOTelSink`` (POST ``/`` or ``/v1/traces``), re-applies PII/PAN
redaction as defense-in-depth, keeps a bounded in-memory buffer, and forwards to Langfuse's public ingestion API
(``LANGFUSE_HOST`` + ``LANGFUSE_PUBLIC_KEY``/``LANGFUSE_SECRET_KEY``) when configured. Never logs secrets.
"""

from __future__ import annotations

import datetime as dt
import os
import uuid
from collections import deque
from typing import Any

import httpx
from fastapi import FastAPI, Request

from velura_modelops.agents.pii_redactor import redact_payload

MAX_BUFFER = 500


class LangfuseForwarder:
    def __init__(
        self,
        host: str | None = None,
        public_key: str | None = None,
        secret_key: str | None = None,
        timeout_s: float = 3.0,
    ) -> None:
        self.host = (host or os.environ.get("LANGFUSE_HOST") or "").rstrip("/")
        self.public_key = public_key or os.environ.get("LANGFUSE_PUBLIC_KEY")
        self.secret_key = secret_key or os.environ.get("LANGFUSE_SECRET_KEY")
        self.timeout_s = timeout_s

    @property
    def enabled(self) -> bool:
        return bool(self.host and self.public_key and self.secret_key)

    def forward(self, trace: dict[str, Any]) -> bool:
        if not self.enabled:
            return False
        event = {
            "id": str(uuid.uuid4()),
            "timestamp": dt.datetime.now(dt.UTC).isoformat(),
            "type": "trace-create",
            "body": {
                "id": str(trace.get("trace_id") or uuid.uuid4()),
                "name": str(trace.get("agent_name", "velura-agent")),
                "input": trace.get("prompt_redacted"),
                "output": trace.get("response_redacted"),
                "metadata": {"redaction_types": trace.get("redaction_types", []), "tool_calls": trace.get("tool_calls", [])},
            },
        }
        try:
            with httpx.Client(timeout=self.timeout_s) as client:
                resp = client.post(
                    f"{self.host}/api/public/ingestion",
                    json={"batch": [event]},
                    auth=(str(self.public_key), str(self.secret_key)),
                )
                return resp.status_code in (200, 201, 207)
        except httpx.HTTPError:
            return False


def create_langfuse_bridge_app(forwarder: LangfuseForwarder | None = None) -> FastAPI:
    fwd = forwarder or LangfuseForwarder()
    buffer: deque[dict[str, Any]] = deque(maxlen=MAX_BUFFER)
    stats = {"received": 0, "forwarded": 0, "redactions_applied": 0}
    app = FastAPI(title="VELURA Langfuse Bridge (redacted traces only)", version="1.0.0")

    async def _ingest(request: Request) -> dict[str, Any]:
        payload = await request.json()
        red, types = redact_payload(payload if isinstance(payload, dict) else {"data": payload})
        stats["received"] += 1
        if types:
            stats["redactions_applied"] += 1
        buffer.append(red)
        forwarded = fwd.forward(red)
        if forwarded:
            stats["forwarded"] += 1
        return {"accepted": True, "forwarded": forwarded, "late_redactions": sorted(set(types))}

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {"status": "ok", "langfuse_forwarding": fwd.enabled}

    @app.post("/")
    async def ingest_root(request: Request) -> dict[str, Any]:
        return await _ingest(request)

    @app.post("/v1/traces")
    async def ingest_traces(request: Request) -> dict[str, Any]:
        return await _ingest(request)

    @app.get("/v1/traces/stats")
    def trace_stats() -> dict[str, Any]:
        return {**stats, "buffered": len(buffer)}

    return app
