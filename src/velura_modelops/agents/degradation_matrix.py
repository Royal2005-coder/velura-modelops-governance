"""8-Group Model Degradation Classification Matrix (SPEC.md §3.5)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

DEGRADATION_GROUPS: tuple[str, ...] = (
    "DATA_DRIFT_COVARIATE",
    "CONCEPT_DRIFT",
    "LABEL_DRIFT_PREVALENCE",
    "DATA_QUALITY_DLQ_PIPELINE",
    "TRAINING_SERVING_SKEW",
    "CALIBRATION_DRIFT",
    "LATENCY_INFRA_DEGRADATION",
    "SUBGROUP_FAIRNESS_REGRESSION",
)


@dataclass(frozen=True)
class DegradationDiagnosis:
    primary_group: str
    matched_groups: list[str]
    severity: str
    root_cause_summary: str
    recommended_action: str


def classify_degradation(signals: dict[str, Any]) -> DegradationDiagnosis:
    """Classify runtime & statistical telemetry into the exact 8-group degradation matrix.

    Distinguishes Payday Peak (DATA_DRIFT_COVARIATE) from Currency Mapping Bug
    (DATA_QUALITY_DLQ_PIPELINE) and true Concept Drift (CONCEPT_DRIFT).
    """
    feature_psi = float(signals.get("feature_psi", 0.0))
    pr_auc_drop = float(signals.get("pr_auc_drop", 0.0))
    prevalence_ratio = float(signals.get("prevalence_ratio", 1.0))
    dlq_rate = float(signals.get("dlq_rate", 0.0))
    currency_mapping_errors = int(signals.get("currency_mapping_errors", 0))
    schema_hash_mismatch = bool(signals.get("schema_hash_mismatch", False))
    skew_diff = float(signals.get("skew_diff", 0.0))
    ece = float(signals.get("ece", 0.0))
    brier_regression_pct = float(signals.get("brier_regression_pct", 0.0))
    redis_p95_ms = float(signals.get("redis_p95_ms", 0.0))
    scorer_p95_ms = float(signals.get("scorer_p95_ms", 0.0))
    fallback_rate = float(signals.get("fallback_rate", 0.0))
    subgroup_recall_drop = float(signals.get("subgroup_recall_drop", 0.0))

    matched: list[str] = []

    if feature_psi > 0.25:
        matched.append("DATA_DRIFT_COVARIATE")
    if pr_auc_drop > 0.05:
        matched.append("CONCEPT_DRIFT")
    if prevalence_ratio > 2.0 or prevalence_ratio < 0.5:
        matched.append("LABEL_DRIFT_PREVALENCE")
    if dlq_rate > 0.005 or currency_mapping_errors > 0:
        matched.append("DATA_QUALITY_DLQ_PIPELINE")
    if schema_hash_mismatch or skew_diff > 1e-9:
        matched.append("TRAINING_SERVING_SKEW")
    if ece > 0.03 or brier_regression_pct > 20.0:
        matched.append("CALIBRATION_DRIFT")
    if redis_p95_ms > 50.0 or scorer_p95_ms > 120.0 or fallback_rate > 0.01:
        matched.append("LATENCY_INFRA_DEGRADATION")
    if subgroup_recall_drop > 0.05:
        matched.append("SUBGROUP_FAIRNESS_REGRESSION")

    if not matched:
        return DegradationDiagnosis(
            primary_group="HEALTHY",
            matched_groups=[],
            severity="INFO",
            root_cause_summary="All 8 model health dimensions are within banking SLO and MRM thresholds.",
            recommended_action="Continue routine Lakehouse Monitoring and Canary observation.",
        )

    # Prioritized root-cause selection (infra/skew/pipeline issues mask downstream statistical metrics)
    priority = [
        "TRAINING_SERVING_SKEW",
        "DATA_QUALITY_DLQ_PIPELINE",
        "LATENCY_INFRA_DEGRADATION",
        "CONCEPT_DRIFT",
        "DATA_DRIFT_COVARIATE",
        "LABEL_DRIFT_PREVALENCE",
        "CALIBRATION_DRIFT",
        "SUBGROUP_FAIRNESS_REGRESSION",
    ]
    primary = next(g for g in priority if g in matched)

    summaries = {
        "TRAINING_SERVING_SKEW": "Feature contract skew detected (feature_schema_hash mismatch or online/offline diff > 1e-9).",
        "DATA_QUALITY_DLQ_PIPELINE": (
            f"Pipeline/schema data quality anomaly (dlq_rate={dlq_rate:.4f}, "
            f"currency_mapping_errors={currency_mapping_errors}) — NOT concept drift."
        ),
        "LATENCY_INFRA_DEGRADATION": (
            f"Hotpath latency/fallback SLO breach (redis_p95={redis_p95_ms:.1f}ms, "
            f"scorer_p95={scorer_p95_ms:.1f}ms, fallback_rate={fallback_rate:.4f})."
        ),
        "CONCEPT_DRIFT": f"Concept drift detected (PR-AUC drop {pr_auc_drop:.3f} > 0.05 with stable feature PSI {feature_psi:.3f}).",
        "DATA_DRIFT_COVARIATE": (
            f"Covariate shift detected (feature_psi={feature_psi:.3f} > 0.25, PR-AUC stable drop={pr_auc_drop:.3f}); "
            "typical of Payday/sale_season volume & amount burst."
        ),
        "LABEL_DRIFT_PREVALENCE": f"Label prevalence shift (ratio={prevalence_ratio:.2f}x baseline).",
        "CALIBRATION_DRIFT": f"Probability calibration drift (ECE={ece:.4f}, Brier regression={brier_regression_pct:.1f}%).",
        "SUBGROUP_FAIRNESS_REGRESSION": f"Subgroup fairness regression (Recall@1%FPR drop={subgroup_recall_drop:.3f} > 0.05).",
    }
    actions = {
        "TRAINING_SERVING_SKEW": "Halt challenger promotion; inspect Dual-Plane Feature Contract & Decision Journal hash.",
        "DATA_QUALITY_DLQ_PIPELINE": "Inspect ISO-8583 DE49 currency mapping / Schema Registry & DLQ replay; do NOT retrain on corrupted inputs.",
        "LATENCY_INFRA_DEGRADATION": "Verify Feast Redis & KServe ONNX pods via Coroot/Prometheus; confirm circuit breaker <120ms fallback health.",
        "CONCEPT_DRIFT": "Trigger Colab GPU CT retraining on latest mature Log-and-Wait labels and run Gate 2 MRM.",
        "DATA_DRIFT_COVARIATE": "Monitor PR-AUC stability and adjust temporary volume/threshold alerting; no emergency retrain needed while PR-AUC holds.",
        "LABEL_DRIFT_PREVALENCE": "Run M06 Platt/Isotonic recalibration and verify chargeback maturation window.",
        "CALIBRATION_DRIFT": "Recalibrate M06 probabilities on recent mature validation slice and re-verify ECE <= 0.02.",
        "SUBGROUP_FAIRNESS_REGRESSION": "Audit slice metrics in 11_subgroup_fairness_slice.json and rebalance training/calibration.",
    }
    severity = "CRITICAL" if primary in ("TRAINING_SERVING_SKEW", "DATA_QUALITY_DLQ_PIPELINE", "LATENCY_INFRA_DEGRADATION", "CONCEPT_DRIFT") else "WARNING"
    return DegradationDiagnosis(
        primary_group=primary,
        matched_groups=matched,
        severity=severity,
        root_cause_summary=summaries[primary],
        recommended_action=actions[primary],
    )
