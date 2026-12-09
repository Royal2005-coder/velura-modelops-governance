# Multi-stage non-root production Dockerfile for VELURA ModelOps & AgentOps services.
# Usage: docker build --target <service> -t ghcr.io/<org>/<service>:1.0.0 .
# Targets: agentgateway, readonly-mcp, promotion-bridge, drift-api, langfuse-bridge

FROM python:3.12-slim AS base

LABEL org.opencontainers.image.source="https://github.com/Royal2005-coder/velura-modelops-governance" \
      org.opencontainers.image.licenses="Apache-2.0"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:/usr/local/bin:$PATH"

RUN apt-get update && apt-get upgrade -y && apt-get install -y --no-install-recommends curl ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir uv

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY data ./data

RUN uv sync --frozen --no-dev --no-cache \
    && groupadd -g 10001 velura \
    && useradd -u 10001 -g 10001 -m -s /usr/sbin/nologin velura \
    && chown -R 10001:10001 /app

USER 10001:10001

FROM base AS agentgateway
EXPOSE 8080
CMD ["uvicorn", "velura_modelops.agents.gateway_app:create_agentgateway_app", "--factory", "--host", "0.0.0.0", "--port", "8080"]

FROM base AS readonly-mcp
EXPOSE 8090
CMD ["uvicorn", "velura_modelops.agents.mcp_readonly:create_readonly_mcp_app", "--factory", "--host", "0.0.0.0", "--port", "8090"]

FROM base AS promotion-bridge
EXPOSE 8095
CMD ["uvicorn", "velura_modelops.gates.gitops_promotion:create_promotion_webhook_app_from_env", "--factory", "--host", "0.0.0.0", "--port", "8095"]

FROM base AS drift-api
EXPOSE 8002
CMD ["uvicorn", "velura_modelops.agents.drift_api:create_drift_api_app", "--factory", "--host", "0.0.0.0", "--port", "8002"]

FROM base AS langfuse-bridge
EXPOSE 8080
CMD ["uvicorn", "velura_modelops.agents.langfuse_bridge:create_langfuse_bridge_app", "--factory", "--host", "0.0.0.0", "--port", "8080"]
