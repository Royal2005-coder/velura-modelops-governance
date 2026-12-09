"""M01: Card Fraud XGBoost + LogisticRegression Baseline + ONNX Export (velura_m01_card_fraud_xgb)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pandas as pd
import xgboost as xgb
from onnxmltools import convert_xgboost
from onnxmltools.convert.common.data_types import FloatTensorType
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from velura_modelops.feature_contract import FEATURE_SCHEMA_HASH, FRAUD_MODEL_V1_FEATURES
from velura_modelops.models.common import (
    ModelEvaluator,
    benchmark_onnx_latency,
    extract_onnx_positive_proba,
)

MODEL_ID = "M01"
MODEL_NAME = "velura_m01_card_fraud_xgb"

DEFAULT_XGB_PARAMS: dict[str, Any] = {
    "n_estimators": 160,
    "max_depth": 5,
    "learning_rate": 0.08,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "min_child_weight": 3.0,
    "eval_metric": "aucpr",
    "tree_method": "hist",
}


@dataclass
class M01TrainResult:
    model_id: str
    model_name: str
    feature_names: list[str]
    feature_schema_hash: str
    baseline_model: Pipeline
    booster: xgb.Booster
    thresholds: dict[str, float]
    metrics: dict[str, float]
    baseline_metrics: dict[str, float]
    onnx_path: Path
    model_json_path: Path
    onnx_max_abs_diff: float
    onnx_nan_max_abs_diff: float
    latency_ms: dict[str, float]


@dataclass
class CardFraudXGBTrainer:
    """Trains LogisticRegression baseline + XGBoost M01 and exports ONNX with <= 1e-5 parity."""

    features: list[str] = field(default_factory=lambda: list(FRAUD_MODEL_V1_FEATURES))
    xgb_params: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_XGB_PARAMS))
    seed: int = 42

    def fit_baseline(self, train: pd.DataFrame) -> Pipeline:
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=2000, random_state=self.seed),
        )
        sample_weight = train["sample_weight"].to_numpy() if "sample_weight" in train else None
        if sample_weight is not None:
            model.fit(train[self.features], train["is_fraud"].to_numpy(), logisticregression__sample_weight=sample_weight)
        else:
            model.fit(train[self.features], train["is_fraud"].to_numpy())
        return model

    def fit_xgboost(self, train: pd.DataFrame, val: pd.DataFrame) -> xgb.Booster:
        x_tr = train[self.features].to_numpy(dtype=np.float32)
        y_tr = train["is_fraud"].to_numpy(dtype=np.int32)
        w_tr = train["sample_weight"].to_numpy(dtype=np.float32) if "sample_weight" in train else None

        x_va = val[self.features].to_numpy(dtype=np.float32)
        y_va = val["is_fraud"].to_numpy(dtype=np.int32)

        fnames = [f"f{i}" for i in range(len(self.features))]
        dtrain = xgb.DMatrix(x_tr, label=y_tr, weight=w_tr, missing=np.nan, feature_names=fnames)
        dval = xgb.DMatrix(x_va, label=y_va, missing=np.nan, feature_names=fnames)

        params = {
            "objective": "binary:logistic",
            "eval_metric": self.xgb_params.get("eval_metric", "aucpr"),
            "max_depth": int(self.xgb_params.get("max_depth", 5)),
            "learning_rate": float(self.xgb_params.get("learning_rate", 0.08)),
            "subsample": float(self.xgb_params.get("subsample", 0.85)),
            "colsample_bytree": float(self.xgb_params.get("colsample_bytree", 0.85)),
            "min_child_weight": float(self.xgb_params.get("min_child_weight", 3.0)),
            "tree_method": self.xgb_params.get("tree_method", "hist"),
            "seed": self.seed,
            "nthread": 2,
        }
        num_round = int(self.xgb_params.get("n_estimators", 160))
        booster = xgb.train(
            params,
            dtrain,
            num_boost_round=num_round,
            evals=[(dtrain, "train"), (dval, "val")],
            early_stopping_rounds=25,
            verbose_eval=False,
        )
        best_iter = getattr(booster, "best_iteration", None)
        if best_iter is not None and best_iter + 1 < booster.num_boosted_rounds():
            booster = booster[: best_iter + 1]
        return booster

    @staticmethod
    def predict_native(booster: xgb.Booster, df: pd.DataFrame, features: list[str]) -> np.ndarray:
        x = df[features].to_numpy(dtype=np.float32)
        return np.asarray(booster.inplace_predict(x, missing=np.nan), dtype=np.float64)

    def export_onnx(self, booster: xgb.Booster, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        # Ensure f0..fN feature names for onnxmltools compatibility
        booster_copy = booster.copy()
        booster_copy.feature_names = [f"f{i}" for i in range(len(self.features))]
        onnx_model = convert_xgboost(
            booster_copy,
            initial_types=[("float_input", FloatTensorType([None, len(self.features)]))],
            target_opset=15,
        )
        output_path.write_bytes(onnx_model.SerializeToString())
        return output_path

    @staticmethod
    def predict_onnx(onnx_path: Path, df: pd.DataFrame, features: list[str]) -> np.ndarray:
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        input_name = sess.get_inputs()[0].name
        x = df[features].to_numpy(dtype=np.float32)
        outputs = sess.run(None, {input_name: x})
        return extract_onnx_positive_proba(outputs)

    def train_and_evaluate(
        self,
        train: pd.DataFrame,
        val: pd.DataFrame,
        test: pd.DataFrame,
        artifact_dir: Path,
    ) -> M01TrainResult:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        baseline = self.fit_baseline(train)
        booster = self.fit_xgboost(train, val)

        onnx_path = self.export_onnx(booster, artifact_dir / "model.onnx")
        model_json_path = artifact_dir / "model.json"
        booster.save_model(str(model_json_path))

        evaluator = ModelEvaluator()
        s_val = self.predict_native(booster, val, self.features)
        y_val = val["is_fraud"].to_numpy(dtype=np.int64)
        thresholds = evaluator.thresholds(y_val, s_val)

        s_test = self.predict_native(booster, test, self.features)
        y_test = test["is_fraud"].to_numpy(dtype=np.int64)
        metrics = evaluator.metrics(y_test, s_test, thresholds)

        b_val = baseline.predict_proba(val[self.features])[:, 1]
        b_thresh = evaluator.thresholds(y_val, b_val)
        b_test = baseline.predict_proba(test[self.features])[:, 1]
        baseline_metrics = evaluator.metrics(y_test, b_test, b_thresh)

        onnx_test = self.predict_onnx(onnx_path, test, self.features)
        max_diff = float(np.max(np.abs(s_test - onnx_test)))

        # Explicit NaN parity probe across all nullable features
        nan_probe = test.head(32).copy()
        for col in ("avg_amount_90d", "std_amount_90d", "amount_to_avg_ratio", "days_since_last_active"):
            if col in nan_probe.columns:
                nan_probe.iloc[:16, nan_probe.columns.get_loc(col)] = np.nan
        native_nan = self.predict_native(booster, nan_probe, self.features)
        onnx_nan = self.predict_onnx(onnx_path, nan_probe, self.features)
        nan_diff = float(np.max(np.abs(native_nan - onnx_nan)))

        latency_ms = benchmark_onnx_latency(str(onnx_path), test[self.features].to_numpy(dtype=np.float32))

        metadata = {
            "model_id": MODEL_ID,
            "model_name": MODEL_NAME,
            "feature_names": self.features,
            "feature_schema_hash": FEATURE_SCHEMA_HASH,
            "thresholds": thresholds,
            "metrics": metrics,
            "onnx_max_abs_diff": max_diff,
            "onnx_nan_max_abs_diff": nan_diff,
        }
        (artifact_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        return M01TrainResult(
            model_id=MODEL_ID,
            model_name=MODEL_NAME,
            feature_names=list(self.features),
            feature_schema_hash=FEATURE_SCHEMA_HASH,
            baseline_model=baseline,
            booster=booster,
            thresholds=thresholds,
            metrics=metrics,
            baseline_metrics=baseline_metrics,
            onnx_path=onnx_path,
            model_json_path=model_json_path,
            onnx_max_abs_diff=max_diff,
            onnx_nan_max_abs_diff=nan_diff,
            latency_ms=latency_ms,
        )
