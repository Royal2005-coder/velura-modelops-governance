"""Gate 4: Human Approval -> Shadow (24h mirror) -> Canary (10% -> 50% -> 100%) -> Auto-Rollback < 60s."""

from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from fastapi import FastAPI
from pydantic import BaseModel, Field

ALLOWED_APPROVER_ROLES = frozenset({"MRM_Lead", "ModelOps_Lead", "Chief_Risk_Officer"})
CANARY_WEIGHT_STAGES = (10, 50, 100)
SCORER_IMAGE_REPO = "ghcr.io/royal2005-coder/kserve-onnx-scorer"
CHAMPION_SERVICE = "velura-scorer-champion"
CANARY_SERVICE = "velura-scorer-canary"
SHADOW_SERVICE = "velura-scorer-shadow"
GATEWAY_NAME = "velura-scorer-gateway"
ALERTMANAGER_WEBHOOK_PORT = 8095


class PromotionGateError(RuntimeError):
    """Raised when Human Approval, MRM Gate, or Supply Chain Gate prerequisites fail."""


@dataclass(frozen=True)
class SLOPolicy:
    """Auto-Rollback triggers matching SPEC.md §3.5 & M1 alertmanager-rollback-rule.yaml."""

    max_error_rate: float = 0.01
    max_p95_latency_ms: float = 120.0
    max_fallback_rate: float = 0.02
    max_psi: float = 0.35
    rollback_sla_seconds: float = 60.0

    def breached_reasons(self, telemetry: dict[str, float]) -> list[str]:
        reasons: list[str] = []
        if telemetry.get("error_rate", 0.0) > self.max_error_rate:
            reasons.append(f"error_rate={telemetry['error_rate']:.4f} > {self.max_error_rate}")
        if telemetry.get("p95_latency_ms", 0.0) > self.max_p95_latency_ms:
            reasons.append(f"p95_latency_ms={telemetry['p95_latency_ms']:.2f} > {self.max_p95_latency_ms}")
        if telemetry.get("fallback_rate", 0.0) > self.max_fallback_rate:
            reasons.append(f"fallback_rate={telemetry['fallback_rate']:.4f} > {self.max_fallback_rate}")
        if telemetry.get("psi", 0.0) > self.max_psi:
            reasons.append(f"psi={telemetry['psi']:.4f} > {self.max_psi}")
        return reasons


def sign_approval_record(record: dict[str, Any], secret: str) -> str:
    canonical = json.dumps(
        {k: v for k, v in record.items() if k != "approval_hmac"},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hmac.new(secret.encode("utf-8"), canonical, hashlib.sha256).hexdigest()


def create_approval_record(
    *,
    model_id: str,
    model_version: str,
    approver_id: str,
    approver_role: str,
    mrm_verdict_path: Path,
    signing_secret: str,
    out_path: Path,
    ticket_id: str = "CHG-VELURA-001",
) -> Path:
    if approver_role not in ALLOWED_APPROVER_ROLES:
        raise PromotionGateError(f"Approver role {approver_role!r} not in {sorted(ALLOWED_APPROVER_ROLES)}")
    verdict = json.loads(mrm_verdict_path.read_text(encoding="utf-8"))
    if not verdict.get("passed") or verdict.get("verdict") != "PASS":
        raise PromotionGateError("Cannot sign human approval for a failed MRM verdict")

    record: dict[str, Any] = {
        "model_id": model_id,
        "model_version": model_version,
        "approver_id": approver_id,
        "approver_role": approver_role,
        "ticket_id": ticket_id,
        "mrm_verdict_sha256": hashlib.sha256(mrm_verdict_path.read_bytes()).hexdigest(),
        "approved_at_utc": dt.datetime.now(dt.UTC).isoformat(),
    }
    record["approval_hmac"] = sign_approval_record(record, signing_secret)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return out_path


def verify_approval_record(approval_path: Path, model_id: str, model_version: str, signing_secret: str) -> dict[str, Any]:
    if not approval_path.exists():
        raise PromotionGateError(f"Human approval missing: {approval_path} is required before promotion")
    rec = json.loads(approval_path.read_text(encoding="utf-8"))
    if rec.get("model_id") != model_id or rec.get("model_version") != model_version:
        raise PromotionGateError("Approval record model_id/model_version mismatch")
    if rec.get("approver_role") not in ALLOWED_APPROVER_ROLES:
        raise PromotionGateError(f"Unauthorized approver role: {rec.get('approver_role')}")
    expected = sign_approval_record(rec, signing_secret)
    if not hmac.compare_digest(expected, str(rec.get("approval_hmac", ""))):
        raise PromotionGateError("Invalid approval_hmac signature")
    return rec


def _default_gateway_doc() -> dict[str, Any]:
    return {
        "apiVersion": "gateway.networking.k8s.io/v1",
        "kind": "Gateway",
        "metadata": {"name": GATEWAY_NAME, "namespace": "risk-hotpath"},
        "spec": {
            "gatewayClassName": "traefik",
            "listeners": [{"name": "http", "protocol": "HTTP", "port": 8080}],
        },
    }


def _default_scorer_deployments(champion_version: str, canary_version: str | None) -> list[dict[str, Any]]:
    cand_tag = canary_version or champion_version
    docs: list[dict[str, Any]] = []
    for track, svc_name, tag in (
        ("champion", CHAMPION_SERVICE, champion_version),
        ("shadow", SHADOW_SERVICE, f"{cand_tag}-shadow"),
        ("canary", CANARY_SERVICE, f"{cand_tag}-canary"),
    ):
        docs.append(
            {
                "apiVersion": "apps/v1",
                "kind": "Deployment",
                "metadata": {
                    "name": svc_name,
                    "namespace": "risk-hotpath",
                    "labels": {"app": "velura-scorer", "track": track},
                },
                "spec": {
                    "replicas": 2 if track == "champion" else 1,
                    "selector": {"matchLabels": {"app": "velura-scorer", "track": track}},
                    "template": {
                        "metadata": {"labels": {"app": "velura-scorer", "track": track}},
                        "spec": {
                            "securityContext": {
                                "runAsNonRoot": True,
                                "runAsUser": 10001,
                                "seccompProfile": {"type": "RuntimeDefault"},
                            },
                            "containers": [
                                {
                                    "name": "kserve-onnx-scorer",
                                    "image": f"{SCORER_IMAGE_REPO}:{tag}",
                                    "ports": [{"containerPort": 8080, "name": "http"}],
                                    "securityContext": {
                                        "runAsNonRoot": True,
                                        "allowPrivilegeEscalation": False,
                                        "capabilities": {"drop": ["ALL"]},
                                    },
                                }
                            ],
                        },
                    },
                },
            }
        )
        docs.append(
            {
                "apiVersion": "v1",
                "kind": "Service",
                "metadata": {
                    "name": svc_name,
                    "namespace": "risk-hotpath",
                    "labels": {"app": "velura-scorer", "track": track},
                },
                "spec": {
                    "selector": {"app": "velura-scorer", "track": track},
                    "ports": [{"name": "http", "port": 8080, "targetPort": 8080}],
                },
            }
        )
    return docs


@dataclass
class GitOpsPromotionBridge:
    """Manages M1-aligned Flux CD Kustomization / HTTPRoute state transitions & < 60s Auto-Rollback."""

    gitops_dir: Path
    slo_policy: SLOPolicy = field(default_factory=SLOPolicy)

    def _httproute_canary_path(self) -> Path:
        return self.gitops_dir / "httproute-canary.yaml"

    def _httproute_legacy_path(self) -> Path:
        return self.gitops_dir / "httproute-scorer.yaml"

    def _deployments_path(self) -> Path:
        return self.gitops_dir / "scorer-deployments.yaml"

    def _kustomization_path(self) -> Path:
        return self.gitops_dir / "kustomization.yaml"

    def _audit_log_path(self) -> Path:
        return self.gitops_dir / "promotion_audit_log.json"

    def _load_existing_gateway_doc(self) -> dict[str, Any]:
        route_path = self._httproute_canary_path()
        if route_path.exists():
            docs = [d for d in yaml.safe_load_all(route_path.read_text(encoding="utf-8")) if isinstance(d, dict)]
            gw = next((d for d in docs if d.get("kind") == "Gateway"), None)
            if gw is not None:
                return gw
        return _default_gateway_doc()

    def _reconcile_deployments(self, champion_version: str, canary_version: str | None) -> None:
        dep_path = self._deployments_path()
        cand_tag = canary_version or champion_version
        tag_by_track = {
            "champion": champion_version,
            "shadow": f"{cand_tag}-shadow",
            "canary": f"{cand_tag}-canary",
        }
        if dep_path.exists():
            docs = [d for d in yaml.safe_load_all(dep_path.read_text(encoding="utf-8")) if isinstance(d, dict)]
            for doc in docs:
                if doc.get("kind") == "Deployment":
                    track = doc.get("metadata", {}).get("labels", {}).get("track")
                    if track in tag_by_track:
                        containers = doc.get("spec", {}).get("template", {}).get("spec", {}).get("containers", [])
                        for c in containers:
                            c["image"] = f"{SCORER_IMAGE_REPO}:{tag_by_track[track]}"
        else:
            docs = _default_scorer_deployments(champion_version, canary_version)
        dep_path.write_text(yaml.safe_dump_all(docs, sort_keys=False), encoding="utf-8")

    def _reconcile_kustomization(self, champion_version: str, canary_version: str | None) -> None:
        kust_path = self._kustomization_path()
        if kust_path.exists():
            kust = yaml.safe_load(kust_path.read_text(encoding="utf-8")) or {}
            resources = list(kust.get("resources") or ["scorer-deployments.yaml", "httproute-canary.yaml"])
        else:
            resources = ["scorer-deployments.yaml", "httproute-canary.yaml"]
            for optional in ("core-services.yaml", "alertmanager-rollback-rule.yaml"):
                if (self.gitops_dir / optional).exists():
                    resources.append(optional)
        kust_doc = {
            "apiVersion": "kustomize.config.k8s.io/v1beta1",
            "kind": "Kustomization",
            "resources": resources,
            "images": [
                {
                    "name": SCORER_IMAGE_REPO,
                    "newName": SCORER_IMAGE_REPO,
                    "newTag": champion_version,
                }
            ],
        }
        kust_path.write_text(yaml.safe_dump(kust_doc, sort_keys=False), encoding="utf-8")

    def write_gitops_state(
        self,
        *,
        champion_version: str,
        canary_version: str | None,
        champion_weight: int,
        canary_weight: int,
        shadow_mirror_enabled: bool,
        phase: str,
    ) -> dict[str, Any]:
        self.gitops_dir.mkdir(parents=True, exist_ok=True)
        if champion_weight + canary_weight != 100:
            raise ValueError("HTTPRoute weights must sum to 100")

        gateway_doc = self._load_existing_gateway_doc()
        backend_refs = [
            {"name": CHAMPION_SERVICE, "port": 8080, "weight": champion_weight},
            {"name": CANARY_SERVICE, "port": 8080, "weight": canary_weight},
        ]
        rule: dict[str, Any] = {
            "matches": [{"path": {"type": "PathPrefix", "value": "/v1/models"}}],
            "backendRefs": backend_refs,
        }
        if shadow_mirror_enabled:
            rule["filters"] = [
                {
                    "type": "RequestMirror",
                    "requestMirror": {"backendRef": {"name": SHADOW_SERVICE, "port": 8080}},
                }
            ]

        httproute = {
            "apiVersion": "gateway.networking.k8s.io/v1",
            "kind": "HTTPRoute",
            "metadata": {
                "name": "velura-scorer-route",
                "namespace": "risk-hotpath",
                "annotations": {
                    "velura.io/canary-progression": "100/0 -> 90/10 -> 50/50 -> 0/100",
                    "velura.io/rollback-sla-seconds": "60",
                    "velura.io/phase": phase,
                    "velura.io/champion-version": champion_version,
                    "velura.io/canary-version": canary_version or "none",
                },
            },
            "spec": {
                "parentRefs": [{"name": GATEWAY_NAME, "namespace": "risk-hotpath"}],
                "rules": [rule],
            },
        }
        self._httproute_canary_path().write_text(
            yaml.safe_dump_all([gateway_doc, httproute], sort_keys=False),
            encoding="utf-8",
        )
        # Keep single-doc HTTPRoute mirror for standalone schema checks
        self._httproute_legacy_path().write_text(yaml.safe_dump(httproute, sort_keys=False), encoding="utf-8")
        self._reconcile_deployments(champion_version, canary_version)
        self._reconcile_kustomization(champion_version, canary_version)
        return httproute

    def read_weights(self) -> tuple[int, int]:
        canary_path = self._httproute_canary_path()
        if canary_path.exists():
            docs = [d for d in yaml.safe_load_all(canary_path.read_text(encoding="utf-8")) if isinstance(d, dict)]
            route_doc = next(d for d in docs if d.get("kind") == "HTTPRoute")
        else:
            route_doc = yaml.safe_load(self._httproute_legacy_path().read_text(encoding="utf-8"))
        refs = route_doc["spec"]["rules"][0]["backendRefs"]
        by_name = {r["name"]: int(r["weight"]) for r in refs}
        return by_name[CHAMPION_SERVICE], by_name[CANARY_SERVICE]

    def deploy_shadow(
        self,
        *,
        model_id: str,
        champion_version: str,
        candidate_version: str,
        approval_path: Path,
        signing_secret: str,
        supply_chain_passed: bool = True,
    ) -> dict[str, Any]:
        if not supply_chain_passed:
            raise PromotionGateError("Gate 3 supply chain check must pass before Shadow deployment")
        verify_approval_record(approval_path, model_id, candidate_version, signing_secret)
        self.write_gitops_state(
            champion_version=champion_version,
            canary_version=candidate_version,
            champion_weight=100,
            canary_weight=0,
            shadow_mirror_enabled=True,
            phase="shadow_24h_mirror",
        )
        return {"phase": "shadow_24h_mirror", "champion_weight": 100, "canary_weight": 0, "shadow_mirror": True}

    def advance_canary(
        self,
        *,
        model_id: str,
        champion_version: str,
        candidate_version: str,
        canary_weight: int,
        approval_path: Path,
        signing_secret: str,
        telemetry: dict[str, float],
    ) -> dict[str, Any]:
        if canary_weight not in CANARY_WEIGHT_STAGES:
            raise ValueError(f"canary_weight must be one of {CANARY_WEIGHT_STAGES}, got {canary_weight}")
        verify_approval_record(approval_path, model_id, candidate_version, signing_secret)

        breaches = self.slo_policy.breached_reasons(telemetry)
        if breaches:
            return self.auto_rollback(
                champion_version=champion_version,
                failed_candidate_version=candidate_version,
                breaches=breaches,
            )

        champ_w = 100 - canary_weight
        phase = "promoted_champion" if canary_weight == 100 else f"canary_{canary_weight}pct"
        self.write_gitops_state(
            champion_version=candidate_version if canary_weight == 100 else champion_version,
            canary_version=candidate_version,
            champion_weight=champ_w,
            canary_weight=canary_weight,
            shadow_mirror_enabled=(canary_weight < 100),
            phase=phase,
        )
        return {
            "phase": phase,
            "rolled_back": False,
            "champion_weight": champ_w,
            "canary_weight": canary_weight,
            "breaches": [],
        }

    def auto_rollback(
        self,
        *,
        champion_version: str,
        failed_candidate_version: str,
        breaches: list[str],
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        self.write_gitops_state(
            champion_version=champion_version,
            canary_version=None,
            champion_weight=100,
            canary_weight=0,
            shadow_mirror_enabled=False,
            phase="auto_rolled_back",
        )
        elapsed_s = time.monotonic() - t0
        event = {
            "phase": "auto_rolled_back",
            "rolled_back": True,
            "restored_champion_version": champion_version,
            "failed_candidate_version": failed_candidate_version,
            "champion_weight": 100,
            "canary_weight": 0,
            "breaches": breaches,
            "rollback_elapsed_seconds": round(elapsed_s, 6),
            "within_60s_sla": elapsed_s < self.slo_policy.rollback_sla_seconds,
            "rolled_back_at_utc": dt.datetime.now(dt.UTC).isoformat(),
        }
        self._audit_log_path().write_text(json.dumps(event, indent=2), encoding="utf-8")
        return event


class AlertItem(BaseModel):
    status: str = "firing"
    labels: dict[str, str] = Field(default_factory=dict)
    annotations: dict[str, str] = Field(default_factory=dict)


class AlertmanagerWebhookPayload(BaseModel):
    status: str = "firing"
    alerts: list[AlertItem] = Field(default_factory=list)


def create_promotion_webhook_app(
    bridge: GitOpsPromotionBridge,
    default_champion_version: str = "v1.0.0",
    default_candidate_version: str = "v1.1.0",
) -> FastAPI:
    """FastAPI receiver for Alertmanager <60s auto-rollback webhooks on :8095."""
    app = FastAPI(title="VELURA GitOps Promotion & Rollback Webhook", version="1.0.0")

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok", "service": "gitops-promotion-webhook", "port": str(ALERTMANAGER_WEBHOOK_PORT)}

    @app.post("/v1/webhooks/alertmanager-rollback")
    def handle_alertmanager_rollback(payload: AlertmanagerWebhookPayload) -> dict[str, Any]:
        firing = [
            a
            for a in payload.alerts
            if a.status == "firing" and a.labels.get("velura_action") == "auto_rollback"
        ]
        if not firing:
            return {"rolled_back": False, "reason": "no_firing_auto_rollback_alert"}

        # Determine champion / candidate versions from current route annotations if available
        champ_ver = default_champion_version
        cand_ver = default_candidate_version
        if bridge._httproute_canary_path().exists():
            docs = [
                d
                for d in yaml.safe_load_all(bridge._httproute_canary_path().read_text(encoding="utf-8"))
                if isinstance(d, dict)
            ]
            route = next((d for d in docs if d.get("kind") == "HTTPRoute"), None)
            if route:
                ann = route.get("metadata", {}).get("annotations", {})
                champ_ver = str(ann.get("velura.io/champion-version") or champ_ver)
                cand_ver = str(ann.get("velura.io/canary-version") or cand_ver)

        breaches = [
            f"{a.labels.get('alertname', 'SLOAlert')}: {a.annotations.get('summary', 'velura_action=auto_rollback')}"
            for a in firing
        ]
        return bridge.auto_rollback(
            champion_version=champ_ver,
            failed_candidate_version=cand_ver,
            breaches=breaches,
        )

    return app


def create_promotion_webhook_app_from_env() -> FastAPI:
    """Zero-arg uvicorn `--factory` entrypoint for the `promotion-bridge` image.

    Env: PROMOTION_GITOPS_DIR (writable working copy of k8s/risk-hotpath, default /tmp/velura-gitops/risk-hotpath),
    ROLLBACK_SLA_SECONDS (default 60), CHAMPION_VERSION (default v1.0.0), CANDIDATE_VERSION (default v1.1.0).
    """
    import os

    gitops_dir = Path(os.environ.get("PROMOTION_GITOPS_DIR", "/tmp/velura-gitops/risk-hotpath"))
    gitops_dir.mkdir(parents=True, exist_ok=True)
    slo = SLOPolicy(rollback_sla_seconds=float(os.environ.get("ROLLBACK_SLA_SECONDS", "60")))
    bridge = GitOpsPromotionBridge(gitops_dir=gitops_dir, slo_policy=slo)
    return create_promotion_webhook_app(
        bridge,
        default_champion_version=os.environ.get("CHAMPION_VERSION", "v1.0.0"),
        default_candidate_version=os.environ.get("CANDIDATE_VERSION", "v1.1.0"),
    )
