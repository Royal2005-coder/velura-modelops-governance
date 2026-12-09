"""M04: Behavioral & Merchant Velocity Scorer (velura_m04_behavioral_velocity)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import lightgbm as lgb
import numpy as np
import onnxruntime as ort
import pandas as pd
from onnxmltools import convert_lightgbm
from onnxmltools.convert.common.data_types import FloatTensorType

from velura_modelops.feature_contract import FEATURE_SCHEMA_HASH, FRAUD_MODEL_V1_FEATURES
from velura_modelops.models.common import (
    ModelEvaluator,
    benchmark_onnx_latency,
    extract_onnx_positive_proba,
)

MODEL_ID = "M04"
MODEL_NAME = "velura_m04_behavioral_velocity"


@dataclass
class M04TrainResult:
    model_id: str
    model_name: str
    feature_names: list[str]
    feature_schema_hash: str
    model: lgb.LGBMClassifier
    thresholds: dict[str, float]
    metrics: dict[str, float]
    onnx_path: Path
    onnx_max_abs_diff: float
    onnx_nan_max_abs_diff: float
    latency_ms: dict[str, float]


@dataclass
class BehavioralVelocityTrainer:
    """Trains LightGBM behavioral/velocity fraud scorer over fraud_model_v1."""

    features: list[str] = field(default_factory=lambda: list(FRAUD_MODEL_V1_FEATURES))
    seed: int = 42

    def fit(self, train: pd.DataFrame, val: pd.DataFrame) -> lgb.LGBMClassifier:
        clf = lgb.LGBMClassifier(
            n_estimators=140,
            max_depth=5,
            num_leaves=28,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_samples=15,
            random_state=self.seed,
            n_jobs=2,
            verbose=-1,
        )
        w = train["sample_weight"].to_numpy(dtype=np.float32) if "sample_weight" in train else None
        clf.fit(
            train[self.features].to_numpy(dtype=np.float32),
            train["is_fraud"].to_numpy(dtype=np.int64),
            sample_weight=w,
            eval_set=[(val[self.features].to_numpy(dtype=np.float32), val["is_fraud"].to_numpy(dtype=np.int64))],
        )
        return clf

    def export_onnx(self, model: lgb.LGBMClassifier, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        onnx_model = convert_lightgbm(
            model,
            initial_types=[("float_input", FloatTensorType([None, len(self.features)]))],
            target_opset=15,
            zipmap=False,
        )
        output_path.write_bytes(onnx_model.SerializeToString())
        return output_path

    @staticmethod
    def predict_onnx(onnx_path: Path, df: pd.DataFrame, features: list[str]) -> np.ndarray:
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        input_name = sess.get_inputs()[0].name
        outputs = sess.run(None, {input_name: df[features].to_numpy(dtype=np.float32)})
        return extract_onnx_positive_proba(outputs)

    def train_and_evaluate(
        self,
        train: pd.DataFrame,
        val: pd.DataFrame,
        test: pd.DataFrame,
        artifact_dir: Path,
    ) -> M04TrainResult:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        model = self.fit(train, val)
        onnx_path = self.export_onnx(model, artifact_dir / "model.onnx")

        evaluator = ModelEvaluator()
        s_val = model.predict_proba(val[self.features].to_numpy(dtype=np.float32))[:, 1]
        y_val = val["is_fraud"].to_numpy(dtype=np.int64)
        thresholds = evaluator.thresholds(y_val, s_val)

        s_test = model.predict_proba(test[self.features].to_numpy(dtype=np.float32))[:, 1]
        y_test = test["is_fraud"].to_numpy(dtype=np.int64)
        metrics = evaluator.metrics(y_test, s_test, thresholds)

        onnx_test = self.predict_onnx(onnx_path, test, self.features)
        max_diff = float(np.max(np.abs(s_test - onnx_test)))

        nan_probe = test.head(32).copy()
        for col in ("avg_amount_90d", "std_amount_90d", "amount_to_avg_ratio", "days_since_last_active"):
            if col in nan_probe.columns:
                nan_probe.iloc[:16, nan_probe.columns.get_loc(col)] = np.nan
        native_nan = model.predict_proba(nan_probe[self.features].to_numpy(dtype=np.float32))[:, 1]
        onnx_nan = self.predict_onnx(onnx_path, nan_probe, self.features)
        nan_diff = float(np.max(np.abs(native_nan - onnx_nan)))

        latency_ms = benchmark_onnx_latency(str(onnx_path), test[self.features].to_numpy(dtype=np.float32))

        (artifact_dir / "metadata.json").write_text(
            json.dumps(
                {
                    "model_id": MODEL_ID,
                    "model_name": MODEL_NAME,
                    "feature_names": self.features,
                    "feature_schema_hash": FEATURE_SCHEMA_HASH,
                    "thresholds": thresholds,
                    "metrics": metrics,
                    "onnx_max_abs_diff": max_diff,
                    "onnx_nan_max_abs_diff": nan_diff,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        return M04TrainResult(
            model_id=MODEL_ID,
            model_name=MODEL_NAME,
            feature_names=list(self.features),
            feature_schema_hash=FEATURE_SCHEMA_HASH,
            model=model,
            thresholds=thresholds,
            metrics=metrics,
            onnx_path=onnx_path,
            onnx_max_abs_diff=max_diff,
            onnx_nan_max_abs_diff=nan_diff,
            latency_ms=latency_ms,
        )
