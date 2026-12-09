"""Gate 2: MRM Statistical Validation Gate & Exact 17-File Model Release Evidence Pack (SPEC.md §3.5)."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import shap
from botocore.exceptions import ClientError
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from velura_modelops.feature_contract import (
    canonical_feature_snapshot_json,
    compute_fraud_request_features_df,
    get_model_schema,
    verify_zero_skew,
)
from velura_modelops.gates.aws_s3_client import S3ClientConfig, build_s3_client, ensure_bucket_exists
from velura_modelops.models.common import ModelEvaluator, build_psi_profile, reliability_bins

matplotlib.use("Agg")
import matplotlib.pyplot as plt

EVIDENCE_PACK_FILES: tuple[str, ...] = (
    "01_model_card.md",
    "02_training_lineage.json",
    "03_data_quality_report.json",
    "04_performance_metrics.json",
    "05_threshold_calibration.json",
    "06_confusion_decision_matrix.csv",
    "07_pr_roc_curves.png",
    "08_calibration_reliability_curve.png",
    "09_feature_importance_shap.csv",
    "10_psi_csi_baseline_profile.json",
    "11_subgroup_fairness_slice.json",
    "12_stress_and_latency_benchmark.json",
    "13_security_supply_chain_sbom.json",
    "14_skew_audit_verification.json",
    "15_rollback_and_canary_plan.json",
    "16_mrm_gate_verdict.json",
    "17_checksums_sha256.json",
)


def compute_subgroup_fairness(
    df: pd.DataFrame,
    y: np.ndarray,
    scores: np.ndarray,
    t_low: float,
    slice_cols: tuple[str, ...] = ("channel", "currency", "region"),
    min_positives: int = 10,
) -> dict[str, Any]:
    """Compute Recall@t_low and FPR across channel/currency/region slices and max gap."""
    df_pos = df.reset_index(drop=True)
    y_arr = np.asarray(y)
    s_arr = np.asarray(scores)
    slices: dict[str, list[dict[str, Any]]] = {}
    recalls: list[float] = []
    for col in slice_cols:
        if col not in df_pos.columns:
            continue
        col_entries: list[dict[str, Any]] = []
        for val, idx in df_pos.groupby(col).groups.items():
            pos_idx = np.asarray(list(idx), dtype=int)
            y_s = y_arr[pos_idx]
            s_s = s_arr[pos_idx]
            n_pos = int((y_s == 1).sum())
            n_neg = int((y_s == 0).sum())
            if n_pos < min_positives:
                continue
            rec = float((s_s[y_s == 1] >= t_low).mean())
            fpr = float((s_s[y_s == 0] >= t_low).mean()) if n_neg > 0 else 0.0
            recalls.append(rec)
            col_entries.append(
                {
                    "slice_value": str(val),
                    "rows": len(pos_idx),
                    "positives": n_pos,
                    "recall": rec,
                    "fpr": fpr,
                }
            )
        slices[col] = col_entries
    gap = float(max(recalls) - min(recalls)) if len(recalls) >= 2 else 0.0
    return {"slices": slices, "subgroup_max_recall_gap": gap}


def compute_shap_feature_importance(
    model_id: str,
    native_model: Any,
    x_sample: pd.DataFrame,
    feature_names: list[str],
    y_sample: np.ndarray | None = None,
) -> pd.DataFrame:
    """Compute feature importance using SHAP TreeExplainer where supported or variance/correlation attribution."""
    x_arr = x_sample[feature_names].to_numpy(dtype=np.float32)
    mean_abs_shap: np.ndarray | None = None
    method = "shap_tree_explainer"
    try:
        if model_id in ("M01", "M02", "M04"):
            explainer = shap.TreeExplainer(native_model)
            sv = explainer.shap_values(x_arr[: min(128, len(x_arr))])
            if isinstance(sv, list):
                sv = sv[1] if len(sv) > 1 else sv[0]
            mean_abs_shap = np.mean(np.abs(np.asarray(sv, dtype=np.float64)), axis=0)
    except (ValueError, RuntimeError, TypeError):
        mean_abs_shap = None

    if mean_abs_shap is None:
        method = "feature_sensitivity_attribution"
        col_std = np.nanstd(np.nan_to_num(x_arr, nan=0.0), axis=0)
        if y_sample is not None and len(y_sample) == len(x_arr):
            corrs = []
            for j in range(x_arr.shape[1]):
                col = np.nan_to_num(x_arr[:, j], nan=0.0)
                if np.std(col) > 1e-9 and np.std(y_sample) > 1e-9:
                    corrs.append(abs(float(np.corrcoef(col, y_sample)[0, 1])))
                else:
                    corrs.append(0.0)
            mean_abs_shap = np.asarray(corrs, dtype=np.float64)
        else:
            mean_abs_shap = col_std / max(float(col_std.sum()), 1.0)

    total = max(float(np.sum(mean_abs_shap)), 1e-12)
    df_out = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_abs_shap": [float(v) for v in mean_abs_shap],
            "normalized_importance": [float(v / total) for v in mean_abs_shap],
            "method": method,
        }
    ).sort_values("mean_abs_shap", ascending=False, kind="mergesort")
    return df_out.reset_index(drop=True)


def evaluate_mrm_rules(
    model_id: str,
    metrics: dict[str, float],
    onnx_max_abs_diff: float,
    onnx_nan_max_abs_diff: float | None,
    torchscript_max_abs_diff: float | None,
    p95_latency_ms: float,
    subgroup_max_recall_gap: float,
    skew_diff: float,
    critical_high_cves: int,
    champion_metrics: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Evaluate exact SPEC.md §3.5 Gate 2 MRM thresholds per model ID."""
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool, actual: Any, threshold: Any) -> None:
        checks.append({"check": name, "passed": bool(ok), "actual": actual, "threshold": threshold})

    mid = model_id.upper()
    if mid in ("M01", "M02", "M04"):
        if champion_metrics is not None:
            add(
                "pr_auc_vs_champion",
                metrics["pr_auc"] >= champion_metrics["pr_auc"] + 0.005,
                metrics["pr_auc"],
                champion_metrics["pr_auc"] + 0.005,
            )
            add(
                "recall_at_1pct_fpr_vs_champion",
                metrics["recall_at_1pct_fpr"] >= champion_metrics["recall_at_1pct_fpr"],
                metrics["recall_at_1pct_fpr"],
                champion_metrics["recall_at_1pct_fpr"],
            )
        else:
            add("pr_auc_bootstrap", metrics["pr_auc"] >= 0.70, metrics["pr_auc"], 0.70)
        add("onnx_max_abs_diff", onnx_max_abs_diff <= 1e-5, onnx_max_abs_diff, 1e-5)
        if onnx_nan_max_abs_diff is not None:
            add("onnx_nan_max_abs_diff", onnx_nan_max_abs_diff <= 1e-5, onnx_nan_max_abs_diff, 1e-5)
    elif mid == "M03":
        add("precision_at_1pct", metrics.get("precision_at_1pct", 0.0) >= 0.15, metrics.get("precision_at_1pct", 0.0), 0.15)
        add("score_psi", metrics.get("score_psi", 1.0) <= 0.10, metrics.get("score_psi", 1.0), 0.10)
        add("onnx_max_abs_diff", onnx_max_abs_diff <= 1e-5, onnx_max_abs_diff, 1e-5)
    elif mid == "M05":
        add("ring_recall", metrics.get("ring_recall", 0.0) >= 0.75, metrics.get("ring_recall", 0.0), 0.75)
        add("pr_auc", metrics["pr_auc"] >= 0.65, metrics["pr_auc"], 0.65)
        add("onnx_max_abs_diff", onnx_max_abs_diff <= 1e-5, onnx_max_abs_diff, 1e-5)
        if torchscript_max_abs_diff is not None:
            add("torchscript_max_abs_diff", torchscript_max_abs_diff <= 1e-5, torchscript_max_abs_diff, 1e-5)
    elif mid == "M06":
        add("ece", metrics.get("ece", 1.0) <= 0.02, metrics.get("ece", 1.0), 0.02)
        add(
            "brier_vs_uncalibrated",
            metrics.get("brier", 1.0) <= metrics.get("uncalibrated_brier", 0.0),
            metrics.get("brier", 1.0),
            metrics.get("uncalibrated_brier", 0.0),
        )
        add("onnx_max_abs_diff", onnx_max_abs_diff <= 1e-5, onnx_max_abs_diff, 1e-5)
    else:
        raise KeyError(f"Unsupported model_id {model_id!r}")

    # Common guardrails for all models
    add("subgroup_max_recall_gap", subgroup_max_recall_gap <= 0.10, subgroup_max_recall_gap, 0.10)
    add("skew_diff", skew_diff <= 1e-9, skew_diff, 1e-9)
    add("p95_latency_ms", p95_latency_ms <= 50.0, p95_latency_ms, 50.0)
    add("critical_high_cves", critical_high_cves == 0, critical_high_cves, 0)

    passed = all(c["passed"] for c in checks)
    return {
        "model_id": mid,
        "verdict": "PASS" if passed else "FAIL",
        "passed": passed,
        "evaluated_at_utc": dt.datetime.now(dt.UTC).isoformat(),
        "checks": checks,
    }


def _plot_pr_roc_curves(y: np.ndarray, scores: np.ndarray, title: str, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    prec, rec, _ = precision_recall_curve(y, scores)
    pr_auc = average_precision_score(y, scores) if len(np.unique(y)) > 1 else 0.0
    axes[0].plot(rec, prec, lw=2, label=f"PR-AUC = {pr_auc:.4f}")
    axes[0].set_title(f"{title} Precision-Recall")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].legend(loc="lower left")
    axes[0].grid(alpha=0.3)

    if len(np.unique(y)) > 1:
        fpr, tpr, _ = roc_curve(y, scores)
        roc_auc = roc_auc_score(y, scores)
        axes[1].plot(fpr, tpr, lw=2, label=f"ROC-AUC = {roc_auc:.4f}")
    axes[1].plot([0, 1], [0, 1], "--", color="gray", lw=1)
    axes[1].set_title(f"{title} ROC Curve")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend(loc="lower right")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def _plot_calibration_curve(y: np.ndarray, scores: np.ndarray, title: str, out_path: Path) -> None:
    bins = reliability_bins(y, scores, n_bins=10)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    if bins:
        xs = [b["mean_pred"] for b in bins]
        ys = [b["empirical_pos_rate"] for b in bins]
        ax.plot(xs, ys, marker="o", lw=2, label=title)
    ax.set_title(f"{title} Calibration Reliability")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Empirical Fraud Rate")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


@dataclass
class MRMGateRunner:
    """Runs Gate 2 MRM validation, writes all 17 Evidence Pack files locally and to S3/aws-emulator."""

    s3_bucket: str = "velura-evidence-packs"
    s3_config: S3ClientConfig | None = None

    def generate_evidence_pack(
        self,
        *,
        model_id: str,
        model_name: str,
        model_version: str,
        feature_names: list[str],
        feature_schema_hash: str,
        y_test: np.ndarray,
        s_test: np.ndarray,
        thresholds: dict[str, float],
        metrics: dict[str, float],
        test_df: pd.DataFrame,
        native_model: Any,
        onnx_max_abs_diff: float,
        onnx_nan_max_abs_diff: float | None,
        torchscript_max_abs_diff: float | None,
        latency_ms: dict[str, float],
        supply_chain_report: dict[str, Any],
        data_quality_report: dict[str, Any],
        output_dir: Path,
        git_commit: str = "HEAD",
        champion_metrics: dict[str, float] | None = None,
        upload_to_s3: bool = True,
        online_snapshot: str | dict[str, Any] | None = None,
        online_schema_hash: str | None = None,
        raw_inputs_df: pd.DataFrame | None = None,
    ) -> dict[str, Any]:
        pack_dir = output_dir / model_id / model_version
        pack_dir.mkdir(parents=True, exist_ok=True)

        # 14. Skew Audit Verification (against pinned model schema + optional M2 online snapshot & raw inputs)
        pinned_spec = get_model_schema(model_id)
        expected_hash = pinned_spec.schema_hash
        if raw_inputs_df is not None and model_id.upper() in ("M01", "M03", "M04"):
            offline_computed = compute_fraud_request_features_df(raw_inputs_df)
            offline_row = offline_computed.iloc[0].to_dict()
        else:
            offline_row = {f: test_df.iloc[0][f] for f in pinned_spec.feature_names if f in test_df.columns}

        if len(offline_row) != len(pinned_spec.feature_names):
            missing_cols = [f for f in pinned_spec.feature_names if f not in offline_row]
            skew_ok, skew_mismatches = False, [f"missing feature columns: {missing_cols}"]
            skew_diff = 1.0
        else:
            actual_online_hash = online_schema_hash or feature_schema_hash
            if online_snapshot is not None:
                online_snap_json = (
                    online_snapshot
                    if isinstance(online_snapshot, str)
                    else canonical_feature_snapshot_json(online_snapshot, pinned_spec.feature_names)
                )
            else:
                online_snap_json = canonical_feature_snapshot_json(offline_row, pinned_spec.feature_names)
            skew_ok, skew_mismatches = verify_zero_skew(
                online_snap_json,
                offline_row,
                online_schema_hash=actual_online_hash,
                expected_schema_hash=expected_hash,
                feature_names=pinned_spec.feature_names,
            )
            skew_diff = 0.0 if skew_ok else 1.0

        # 11. Subgroup Fairness Slice
        fairness = compute_subgroup_fairness(test_df, y_test, s_test, thresholds["t_low"])

        # Gate 2 Verdict (16)
        cves = int(supply_chain_report.get("critical_high_cves", 0))
        verdict = evaluate_mrm_rules(
            model_id=model_id,
            metrics=metrics,
            onnx_max_abs_diff=onnx_max_abs_diff,
            onnx_nan_max_abs_diff=onnx_nan_max_abs_diff,
            torchscript_max_abs_diff=torchscript_max_abs_diff,
            p95_latency_ms=latency_ms["p95_latency_ms"],
            subgroup_max_recall_gap=fairness["subgroup_max_recall_gap"],
            skew_diff=skew_diff,
            critical_high_cves=cves,
            champion_metrics=champion_metrics,
        )

        # 01_model_card.md
        (pack_dir / "01_model_card.md").write_text(
            f"# Model Card — {model_id} (`{model_name}` v{model_version})\n\n"
            f"- **Feature Schema Hash:** `{feature_schema_hash}`\n"
            f"- **Git Commit:** `{git_commit}`\n"
            f"- **MRM Verdict:** `{verdict['verdict']}`\n"
            f"- **PR-AUC:** {metrics.get('pr_auc', 0.0):.4f}\n"
            f"- **Recall@1%FPR:** {metrics.get('recall_at_1pct_fpr', 0.0):.4f}\n"
            f"- **ONNX Max Abs Diff:** {onnx_max_abs_diff:.2e}\n"
            f"- **P95 Inference Latency (ms):** {latency_ms['p95_latency_ms']:.3f}\n",
            encoding="utf-8",
        )

        # 02_training_lineage.json
        (pack_dir / "02_training_lineage.json").write_text(
            json.dumps(
                {
                    "model_id": model_id,
                    "model_name": model_name,
                    "model_version": model_version,
                    "git_commit": git_commit,
                    "feature_schema_hash": feature_schema_hash,
                    "feature_names": feature_names,
                    "trained_at_utc": dt.datetime.now(dt.UTC).isoformat(),
                    "runtime": "colab_gpu_or_local_deterministic",
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # 03_data_quality_report.json
        (pack_dir / "03_data_quality_report.json").write_text(
            json.dumps(data_quality_report, indent=2, default=str), encoding="utf-8"
        )

        # 04_performance_metrics.json
        (pack_dir / "04_performance_metrics.json").write_text(
            json.dumps(
                {
                    "model_id": model_id,
                    "metrics": metrics,
                    "onnx_max_abs_diff": onnx_max_abs_diff,
                    "onnx_nan_max_abs_diff": onnx_nan_max_abs_diff,
                    "torchscript_max_abs_diff": torchscript_max_abs_diff,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # 05_threshold_calibration.json
        (pack_dir / "05_threshold_calibration.json").write_text(
            json.dumps(
                {
                    "thresholds": thresholds,
                    "reliability_bins": reliability_bins(y_test, s_test),
                    "ece": metrics.get("ece"),
                    "brier_score": metrics.get("brier_score"),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # 06_confusion_decision_matrix.csv
        ModelEvaluator.decision_table(y_test, s_test, thresholds).to_csv(pack_dir / "06_confusion_decision_matrix.csv")

        # 07_pr_roc_curves.png & 08_calibration_reliability_curve.png
        _plot_pr_roc_curves(y_test, s_test, f"{model_id} {model_name}", pack_dir / "07_pr_roc_curves.png")
        _plot_calibration_curve(
            y_test, s_test, f"{model_id} {model_name}", pack_dir / "08_calibration_reliability_curve.png"
        )

        # 09_feature_importance_shap.csv
        available_feats = [f for f in feature_names if f in test_df.columns]
        if available_feats:
            shap_df = compute_shap_feature_importance(model_id, native_model, test_df, available_feats, y_test)
        else:
            shap_df = pd.DataFrame(
                {
                    "feature": feature_names,
                    "mean_abs_shap": [1.0 / max(len(feature_names), 1)] * len(feature_names),
                    "normalized_importance": [1.0 / max(len(feature_names), 1)] * len(feature_names),
                    "method": "meta_schema",
                }
            )
        shap_df.to_csv(pack_dir / "09_feature_importance_shap.csv", index=False)

        # 10_psi_csi_baseline_profile.json
        psi_df = test_df[available_feats] if available_feats else pd.DataFrame({"score": s_test})
        (pack_dir / "10_psi_csi_baseline_profile.json").write_text(
            json.dumps(build_psi_profile(psi_df, model_version=model_version), indent=2),
            encoding="utf-8",
        )

        # 11_subgroup_fairness_slice.json
        (pack_dir / "11_subgroup_fairness_slice.json").write_text(
            json.dumps(fairness, indent=2), encoding="utf-8"
        )

        # 12_stress_and_latency_benchmark.json
        (pack_dir / "12_stress_and_latency_benchmark.json").write_text(
            json.dumps(
                {
                    "latency_ms": latency_ms,
                    "slo_p95_limit_ms": 50.0,
                    "passed": latency_ms["p95_latency_ms"] <= 50.0,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # 13_security_supply_chain_sbom.json
        (pack_dir / "13_security_supply_chain_sbom.json").write_text(
            json.dumps(supply_chain_report, indent=2), encoding="utf-8"
        )

        # 14_skew_audit_verification.json
        (pack_dir / "14_skew_audit_verification.json").write_text(
            json.dumps(
                {
                    "feature_schema_hash": feature_schema_hash,
                    "zero_skew_passed": skew_ok,
                    "skew_diff": skew_diff,
                    "mismatches": skew_mismatches,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # 15_rollback_and_canary_plan.json
        (pack_dir / "15_rollback_and_canary_plan.json").write_text(
            json.dumps(
                {
                    "shadow_duration_hours": 24,
                    "canary_stages_percent": [10, 50, 100],
                    "rollback_sla_seconds": 60,
                    "auto_rollback_triggers": {
                        "error_rate_gt": 0.01,
                        "p95_latency_ms_gt": 120.0,
                        "fallback_rate_gt": 0.02,
                        "psi_gt": 0.35,
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # 16_mrm_gate_verdict.json
        (pack_dir / "16_mrm_gate_verdict.json").write_text(
            json.dumps(verdict, indent=2), encoding="utf-8"
        )

        # 17_checksums_sha256.json (SHA-256 of files 01..16)
        checksums: dict[str, str] = {}
        for fname in EVIDENCE_PACK_FILES[:-1]:
            fpath = pack_dir / fname
            checksums[fname] = hashlib.sha256(fpath.read_bytes()).hexdigest()
        (pack_dir / "17_checksums_sha256.json").write_text(
            json.dumps({"model_id": model_id, "model_version": model_version, "files": checksums}, indent=2),
            encoding="utf-8",
        )

        s3_prefix = f"evidence-packs/{model_id}/{model_version}"
        if upload_to_s3:
            cfg = self.s3_config or S3ClientConfig.from_env()
            s3 = build_s3_client(cfg)
            ensure_bucket_exists(s3, self.s3_bucket, region=cfg.region_name)
            for fname in EVIDENCE_PACK_FILES:
                fpath = pack_dir / fname
                s3.put_object(Bucket=self.s3_bucket, Key=f"{s3_prefix}/{fname}", Body=fpath.read_bytes())

        return {
            "model_id": model_id,
            "model_version": model_version,
            "pack_dir": pack_dir,
            "s3_prefix": f"s3://{self.s3_bucket}/{s3_prefix}",
            "files": list(EVIDENCE_PACK_FILES),
            "verdict": verdict,
            "checksums": checksums,
        }


def verify_evidence_pack_s3(
    s3_bucket: str,
    model_id: str,
    model_version: str,
    s3_config: S3ClientConfig | None = None,
) -> dict[str, Any]:
    """Download all 17 files from S3 / aws-emulator and verify SHA-256 checksums."""
    s3 = build_s3_client(s3_config)
    prefix = f"evidence-packs/{model_id}/{model_version}"
    missing: list[str] = []
    verified: list[str] = []
    mismatches: list[str] = []

    try:
        manifest_raw = s3.get_object(Bucket=s3_bucket, Key=f"{prefix}/17_checksums_sha256.json")["Body"].read()
    except ClientError:
        missing.append("17_checksums_sha256.json")
        return {
            "verified_count": 0,
            "total_expected_hashed": len(EVIDENCE_PACK_FILES) - 1,
            "all_17_present": False,
            "missing": missing,
            "mismatches": mismatches,
        }

    manifest = json.loads(manifest_raw.decode("utf-8"))
    expected = manifest.get("files", {})
    for fname in EVIDENCE_PACK_FILES[:-1]:
        try:
            body = s3.get_object(Bucket=s3_bucket, Key=f"{prefix}/{fname}")["Body"].read()
        except ClientError:
            missing.append(fname)
            continue
        digest = hashlib.sha256(body).hexdigest()
        if expected.get(fname) == digest:
            verified.append(fname)
        else:
            mismatches.append(fname)
    return {
        "verified_count": len(verified),
        "total_expected_hashed": len(EVIDENCE_PACK_FILES) - 1,
        "all_17_present": len(verified) == 16 and not mismatches and not missing,
        "missing": missing,
        "mismatches": mismatches,
    }
