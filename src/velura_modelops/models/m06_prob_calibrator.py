"""M06: Probability Calibrator (Isotonic Regression + Platt Scaling) (velura_m06_prob_calibrator)."""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from torch import nn

from velura_modelops.feature_contract import ModelSchemaSpec, get_model_schema
from velura_modelops.models.common import (
    ModelEvaluator,
    benchmark_onnx_latency,
    compute_brier,
    compute_ece,
    extract_onnx_positive_proba,
)

MODEL_ID = "M06"
MODEL_NAME = "velura_m06_prob_calibrator"


def _safe_logit(p: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


class IsotonicOnnxModule(nn.Module):
    """Exact piecewise-linear PyTorch representation of sklearn IsotonicRegression for ONNX export."""

    def __init__(self, x_thresholds: np.ndarray, y_thresholds: np.ndarray) -> None:
        super().__init__()
        xs = np.asarray(x_thresholds, dtype=np.float32)
        ys = np.asarray(y_thresholds, dtype=np.float32)
        self.register_buffer("y0", torch.tensor(float(ys[0]), dtype=torch.float32))
        if len(xs) > 1:
            dx = np.maximum(xs[1:] - xs[:-1], 1e-7)
            slopes = (ys[1:] - ys[:-1]) / dx
            self.register_buffer("x_starts", torch.from_numpy(xs[:-1]))
            self.register_buffer("dx", torch.from_numpy(dx))
            self.register_buffer("slopes", torch.from_numpy(slopes))
        else:
            self.register_buffer("x_starts", torch.zeros(1, dtype=torch.float32))
            self.register_buffer("dx", torch.ones(1, dtype=torch.float32))
            self.register_buffer("slopes", torch.zeros(1, dtype=torch.float32))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = features[:, 0:1]
        delta = torch.clamp(x - self.x_starts, min=0.0)
        delta = torch.minimum(delta, self.dx)
        return self.y0 + torch.sum(delta * self.slopes, dim=1)


def export_calibrator_onnx(
    *,
    selected_method: str,
    platt_model: LogisticRegression,
    isotonic_model: IsotonicRegression,
    n_features: int,
    sample_x: np.ndarray,
    onnx_path: Path,
) -> Path:
    """Export the selected calibration model (Platt OR Isotonic) to ONNX."""
    if selected_method == "isotonic_regression":
        mod = IsotonicOnnxModule(isotonic_model.X_thresholds_, isotonic_model.y_thresholds_).eval()
        torch.onnx.export(
            mod,
            torch.from_numpy(sample_x[:1].astype(np.float32)),
            str(onnx_path),
            input_names=["float_input"],
            output_names=["calibrated_probability"],
            dynamic_axes={"float_input": {0: "batch"}, "calibrated_probability": {0: "batch"}},
            opset_version=15,
            dynamo=False,
        )
    else:
        onnx_model = convert_sklearn(
            platt_model,
            initial_types=[("float_input", FloatTensorType([None, n_features]))],
            target_opset=15,
            options={id(platt_model): {"zipmap": False}},
        )
        onnx_path.write_bytes(onnx_model.SerializeToString())
    return onnx_path


@dataclass
class M06TrainResult:
    model_id: str
    model_name: str
    feature_names: list[str]
    feature_schema_hash: str
    selected_method: str
    isotonic_model: IsotonicRegression
    platt_model: LogisticRegression
    thresholds: dict[str, float]
    metrics: dict[str, float]
    onnx_path: Path
    calibrator_pkl_path: Path
    onnx_max_abs_diff: float
    latency_ms: dict[str, float]


@dataclass
class ProbabilityCalibratorTrainer:
    """Calibrates raw M01/M02/M04 fraud scores via Isotonic Regression + Platt Scaling."""

    schema_spec: ModelSchemaSpec = field(default_factory=lambda: get_model_schema(MODEL_ID))

    @property
    def features(self) -> list[str]:
        return list(self.schema_spec.feature_names)

    def train_and_evaluate(
        self,
        y_cal: np.ndarray,
        s_m01_cal: np.ndarray,
        s_m02_cal: np.ndarray,
        s_m04_cal: np.ndarray,
        y_test: np.ndarray,
        s_m01_test: np.ndarray,
        s_m02_test: np.ndarray,
        s_m04_test: np.ndarray,
        is_ecom_cal: np.ndarray,
        is_foreign_cal: np.ndarray,
        is_ecom_test: np.ndarray,
        is_foreign_test: np.ndarray,
        artifact_dir: Path,
    ) -> M06TrainResult:
        artifact_dir.mkdir(parents=True, exist_ok=True)

        # Build meta-feature matrix matching CALIBRATION_META_V1_SCHEMA
        x_cal = np.column_stack(
            [
                s_m01_cal,
                s_m02_cal,
                s_m04_cal,
                _safe_logit(s_m01_cal),
                is_ecom_cal,
                is_foreign_cal,
            ]
        ).astype(np.float32)
        x_test = np.column_stack(
            [
                s_m01_test,
                s_m02_test,
                s_m04_test,
                _safe_logit(s_m01_test),
                is_ecom_test,
                is_foreign_test,
            ]
        ).astype(np.float32)

        # Fit Isotonic & Platt on full calibration fold (using out-of-fold split for threshold estimation)
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        oof_platt = np.zeros(len(y_cal), dtype=np.float64)
        oof_iso = np.zeros(len(y_cal), dtype=np.float64)
        for tr_idx, va_idx in skf.split(x_cal, y_cal):
            p_fold = LogisticRegression(C=1.0, max_iter=1000).fit(x_cal[tr_idx], y_cal[tr_idx])
            oof_platt[va_idx] = p_fold.predict_proba(x_cal[va_idx])[:, 1]
            i_fold = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(
                s_m01_cal[tr_idx], y_cal[tr_idx]
            )
            oof_iso[va_idx] = np.asarray(i_fold.predict(s_m01_cal[va_idx]), dtype=np.float64)

        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(s_m01_cal, y_cal)

        platt = LogisticRegression(C=1.0, max_iter=1000)
        platt.fit(x_cal, y_cal)

        iso_ece = compute_ece(y_cal, oof_iso)
        platt_ece = compute_ece(y_cal, oof_platt)
        iso_brier = compute_brier(y_cal, oof_iso)
        platt_brier = compute_brier(y_cal, oof_platt)

        # Pick method minimizing Brier + ECE on OOF calibration fold
        if platt_brier <= iso_brier + 0.002 and platt_ece <= iso_ece + 0.005:
            selected = "platt_meta_logistic"
            cal_test = platt.predict_proba(x_test)[:, 1]
            cal_val = oof_platt
        else:
            selected = "isotonic_regression"
            cal_test = np.asarray(iso.predict(s_m01_test), dtype=np.float64)
            cal_val = oof_iso

        uncal_brier = compute_brier(y_test, s_m01_test)
        uncal_ece = compute_ece(y_test, s_m01_test)
        cal_brier = compute_brier(y_test, cal_test)
        cal_ece = compute_ece(y_test, cal_test)

        # Export the selected calibration method (Platt OR Isotonic) to ONNX
        onnx_path = export_calibrator_onnx(
            selected_method=selected,
            platt_model=platt,
            isotonic_model=iso,
            n_features=len(self.features),
            sample_x=x_test,
            onnx_path=artifact_dir / "model.onnx",
        )

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        input_name = sess.get_inputs()[0].name
        onnx_preds = extract_onnx_positive_proba(sess.run(None, {input_name: x_test}))
        max_diff = float(np.max(np.abs(cal_test - onnx_preds)))
        latency_ms = benchmark_onnx_latency(str(onnx_path), x_test)
        platt_native_test = platt.predict_proba(x_test)[:, 1]

        pkl_path = artifact_dir / "calibrator.pkl"
        with pkl_path.open("wb") as fh:
            pickle.dump({"isotonic": iso, "platt": platt, "selected": selected}, fh)

        evaluator = ModelEvaluator()
        thresholds = evaluator.thresholds(y_cal, cal_val)
        metrics = evaluator.metrics(y_test, cal_test, thresholds)
        metrics.update(
            {
                "uncalibrated_brier": uncal_brier,
                "uncalibrated_ece": uncal_ece,
                "calibrated_brier": cal_brier,
                "calibrated_ece": cal_ece,
                "isotonic_ece": float(compute_ece(y_test, iso.predict(s_m01_test))),
                "platt_ece": float(compute_ece(y_test, platt_native_test)),
                "brier": cal_brier,
                "ece": cal_ece,
            }
        )

        (artifact_dir / "metadata.json").write_text(
            json.dumps(
                {
                    "model_id": MODEL_ID,
                    "model_name": MODEL_NAME,
                    "selected_method": selected,
                    "feature_names": self.features,
                    "feature_schema_hash": self.schema_spec.schema_hash,
                    "thresholds": thresholds,
                    "metrics": metrics,
                    "onnx_max_abs_diff": max_diff,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        return M06TrainResult(
            model_id=MODEL_ID,
            model_name=MODEL_NAME,
            feature_names=self.features,
            feature_schema_hash=self.schema_spec.schema_hash,
            selected_method=selected,
            isotonic_model=iso,
            platt_model=platt,
            thresholds=thresholds,
            metrics=metrics,
            onnx_path=onnx_path,
            calibrator_pkl_path=pkl_path,
            onnx_max_abs_diff=max_diff,
            latency_ms=latency_ms,
        )
