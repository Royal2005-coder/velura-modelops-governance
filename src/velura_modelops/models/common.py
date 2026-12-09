"""Shared evaluation, calibration, PSI profile, and ONNX parity utilities for M01-M06."""

from __future__ import annotations

import bisect
import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import onnxruntime as ort
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score

DECLINE_FPR = 0.001
STEP_UP_FPR = 0.01
QUANTILES = [i / 10 for i in range(1, 10)]
MISSING_BIN = "missing"
PSI_EPS = 1e-4


def threshold_at_fpr(y: np.ndarray, score: np.ndarray, fpr: float) -> float:
    """Smallest score threshold flagging at most `fpr` of negatives."""
    neg = score[y == 0]
    if len(neg) == 0:
        return 0.5
    return float(np.quantile(neg, 1.0 - fpr))


def recall_at_fpr(y: np.ndarray, score: np.ndarray, fpr: float) -> float:
    """Recall of positives at the given negative false-positive budget."""
    pos = score[y == 1]
    if len(pos) == 0:
        return 0.0
    t = threshold_at_fpr(y, score, fpr)
    return float((pos >= t).mean())


def precision_at_top_fraction(y: np.ndarray, score: np.ndarray, frac: float = 0.01) -> float:
    """Precision among the top `frac` highest-scored samples."""
    k = max(math.ceil(len(y) * frac), 1)
    top_idx = np.argsort(score)[::-1][:k]
    return float(y[top_idx].mean())


def compute_ece(y: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) over equal-width probability bins."""
    y_arr = np.asarray(y, dtype=np.float64)
    p_arr = np.clip(np.asarray(prob, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_arr)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (p_arr >= lo) & (p_arr <= hi)
        else:
            mask = (p_arr >= lo) & (p_arr < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            acc = float(y_arr[mask].mean())
            conf = float(p_arr[mask].mean())
            ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def compute_brier(y: np.ndarray, prob: np.ndarray) -> float:
    """Brier score loss."""
    return float(brier_score_loss(y, np.clip(prob, 0.0, 1.0)))


def reliability_bins(y: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> list[dict[str, float]]:
    """Return bin-level calibration statistics for reliability diagrams."""
    y_arr = np.asarray(y, dtype=np.float64)
    p_arr = np.clip(np.asarray(prob, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows: list[dict[str, float]] = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p_arr >= lo) & (p_arr <= hi if i == n_bins - 1 else p_arr < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            rows.append(
                {
                    "bin_lo": float(lo),
                    "bin_hi": float(hi),
                    "count": cnt,
                    "mean_pred": float(p_arr[mask].mean()),
                    "empirical_pos_rate": float(y_arr[mask].mean()),
                }
            )
    return rows


def _bin_value(value: Any, edges: list[float]) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return MISSING_BIN
    return str(bisect.bisect_left(edges, float(value)))


def build_psi_profile(df: pd.DataFrame, model_version: str | None = None) -> dict[str, Any]:
    """Build quantile-bin reference profile matching card-fraud-platform/ml/fraud_ml/profile.py."""
    inputs: dict[str, Any] = {}
    for c in df.columns:
        s = pd.to_numeric(df[c], errors="coerce").astype("float64")
        edges = sorted(set(np.nanquantile(s, QUANTILES).round(6).tolist())) if s.notna().any() else []
        bins = s.map(lambda v, e=edges: _bin_value(v, e))
        inputs[c] = {
            "edges": edges,
            "shares": {str(k): float(v) for k, v in bins.value_counts(normalize=True).round(6).to_dict().items()},
        }
    return {"model_version": model_version, "inputs": inputs}


def psi_against(profile: dict[str, Any], df: pd.DataFrame) -> dict[str, float]:
    """Compute PSI per column against a reference profile."""
    out: dict[str, float] = {}
    for c, spec in profile["inputs"].items():
        if c not in df:
            continue
        edges = spec["edges"]
        live = pd.to_numeric(df[c], errors="coerce").astype("float64").map(lambda v, e=edges: _bin_value(v, e))
        a = live.value_counts(normalize=True).to_dict()
        e = spec["shares"]
        out[c] = float(
            sum(
                (max(a.get(b, 0.0), PSI_EPS) - max(e.get(b, 0.0), PSI_EPS))
                * math.log(max(a.get(b, 0.0), PSI_EPS) / max(e.get(b, 0.0), PSI_EPS))
                for b in set(a) | set(e)
            )
        )
    return out


def compute_score_psi(ref_scores: np.ndarray, cur_scores: np.ndarray) -> float:
    """Compute PSI of 1D score arrays."""
    prof = build_psi_profile(pd.DataFrame({"score": ref_scores}))
    return float(psi_against(prof, pd.DataFrame({"score": cur_scores}))["score"])


def extract_onnx_positive_proba(outputs: list[Any]) -> np.ndarray:
    """Extract positive-class probability vector from ONNX Runtime outputs."""
    if len(outputs) >= 2:
        probs = outputs[1]
        if isinstance(probs, list):
            return np.array([float(d.get(1, d.get("1", 0.0))) for d in probs], dtype=np.float64)
        arr = np.asarray(probs, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] >= 2:
            return arr[:, 1]
        return arr.reshape(-1)
    arr = np.asarray(outputs[0], dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] >= 2:
        return arr[:, 1]
    return arr.reshape(-1)


def benchmark_onnx_latency(onnx_path: str, sample_x: np.ndarray, iterations: int = 100) -> dict[str, float]:
    """Measure single-request ONNX inference P50/P95/P99 latency in milliseconds."""
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    row = sample_x[:1].astype(np.float32)
    # Warmup
    for _ in range(10):
        sess.run(None, {input_name: row})
    latencies_ms: list[float] = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        sess.run(None, {input_name: row})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "p50_latency_ms": float(np.percentile(arr, 50)),
        "p95_latency_ms": float(np.percentile(arr, 95)),
        "p99_latency_ms": float(np.percentile(arr, 99)),
        "mean_latency_ms": float(arr.mean()),
    }


@dataclass
class ModelEvaluator:
    """Thresholds from validation, metrics on test, and promotion decision."""

    min_pr_auc_gain: float = 0.005

    @staticmethod
    def thresholds(y_val: np.ndarray, s_val: np.ndarray) -> dict[str, float]:
        return {
            "t_low": threshold_at_fpr(y_val, s_val, STEP_UP_FPR),
            "t_high": threshold_at_fpr(y_val, s_val, DECLINE_FPR),
        }

    @staticmethod
    def metrics(y: np.ndarray, s: np.ndarray, t: dict[str, float]) -> dict[str, float]:
        decline = s >= t["t_high"]
        step_up = (s >= t["t_low"]) & (s < t["t_high"])
        tp = int((decline & (y == 1)).sum())
        roc = float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else 0.5
        pr = float(average_precision_score(y, s)) if len(np.unique(y)) > 1 else 0.0
        return {
            "pr_auc": pr,
            "roc_auc": roc,
            "recall_at_1pct_fpr": recall_at_fpr(y, s, 0.01),
            "precision_at_t_high": tp / max(int(decline.sum()), 1),
            "recall_at_t_high": tp / max(int(y.sum()), 1),
            "decline_rate": float(decline.mean()),
            "step_up_rate": float(step_up.mean()),
            "brier_score": compute_brier(y, s),
            "ece": compute_ece(y, s),
            "test_rows": float(len(y)),
            "test_fraud_rate": float(y.mean()),
        }

    def passed(self, new: dict[str, float], champion: dict[str, float] | None) -> bool:
        if champion is None:
            return True
        return (
            new["pr_auc"] - champion["pr_auc"] >= self.min_pr_auc_gain
            and new["recall_at_1pct_fpr"] >= champion["recall_at_1pct_fpr"]
        )

    @staticmethod
    def pr_curve_points(y: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p, r, _ = precision_recall_curve(y, s)
        return p, r

    @staticmethod
    def decision_table(y: np.ndarray, s: np.ndarray, t: dict[str, float]) -> pd.DataFrame:
        decision = np.where(s >= t["t_high"], "decline", np.where(s >= t["t_low"], "step_up", "approve"))
        return pd.crosstab(pd.Series(decision, name="decision"), pd.Series(y, name="is_fraud"))
