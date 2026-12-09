"""M03: Zero-Day Anomaly Detector using Isolation Forest + ONNX Export (velura_m03_anomaly_isoforest)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from velura_modelops.feature_contract import FEATURE_SCHEMA_HASH, FRAUD_MODEL_V1_FEATURES
from velura_modelops.models.common import (
    ModelEvaluator,
    benchmark_onnx_latency,
    compute_score_psi,
    precision_at_top_fraction,
)

MODEL_ID = "M03"
MODEL_NAME = "velura_m03_anomaly_isoforest"


@dataclass
class M03TrainResult:
    model_id: str
    model_name: str
    feature_names: list[str]
    feature_schema_hash: str
    pipeline: Pipeline
    thresholds: dict[str, float]
    metrics: dict[str, float]
    onnx_path: Path
    onnx_max_abs_diff: float
    latency_ms: dict[str, float]


@dataclass
class AnomalyIsoForestTrainer:
    """Unsupervised IsolationForest zero-day anomaly detector over fraud_model_v1."""

    features: list[str] = field(default_factory=lambda: list(FRAUD_MODEL_V1_FEATURES))
    contamination: float = 0.02
    seed: int = 42

    def fit(self, train: pd.DataFrame) -> Pipeline:
        # Train predominantly on legitimate/normal patterns for zero-day outlier detection
        normal = train[train["is_fraud"] == 0] if "is_fraud" in train and (train["is_fraud"] == 0).any() else train
        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "iforest",
                    IsolationForest(
                        n_estimators=120,
                        contamination=self.contamination,
                        random_state=self.seed,
                        n_jobs=2,
                    ),
                ),
            ]
        )
        pipe.fit(normal[self.features].to_numpy(dtype=np.float32))
        return pipe

    @staticmethod
    def raw_to_anomaly_score(decision_scores: np.ndarray) -> np.ndarray:
        """Map IsolationForest decision_function (higher=more normal) into [0, 1] anomaly score."""
        return 1.0 / (1.0 + np.exp(4.0 * np.asarray(decision_scores, dtype=np.float64)))

    def predict_native(self, pipeline: Pipeline, df: pd.DataFrame) -> np.ndarray:
        dec = pipeline.decision_function(df[self.features].to_numpy(dtype=np.float32))
        return self.raw_to_anomaly_score(dec)

    def export_onnx(self, pipeline: Pipeline, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        onnx_model = convert_sklearn(
            pipeline,
            initial_types=[("float_input", FloatTensorType([None, len(self.features)]))],
            target_opset={"": 15, "ai.onnx.ml": 3},
        )
        output_path.write_bytes(onnx_model.SerializeToString())
        return output_path

    def predict_onnx(self, onnx_path: Path, df: pd.DataFrame) -> np.ndarray:
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        input_name = sess.get_inputs()[0].name
        outputs = sess.run(None, {input_name: df[self.features].to_numpy(dtype=np.float32)})
        # skl2onnx IsolationForest outputs [labels, scores] where scores match decision_function
        raw_scores = np.asarray(outputs[1], dtype=np.float64).reshape(-1)
        return self.raw_to_anomaly_score(raw_scores)

    def train_and_evaluate(
        self,
        train: pd.DataFrame,
        val: pd.DataFrame,
        test: pd.DataFrame,
        artifact_dir: Path,
    ) -> M03TrainResult:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        pipe = self.fit(train)
        onnx_path = self.export_onnx(pipe, artifact_dir / "model.onnx")

        evaluator = ModelEvaluator()
        s_val = self.predict_native(pipe, val)
        y_val = val["is_fraud"].to_numpy(dtype=np.int64)
        thresholds = evaluator.thresholds(y_val, s_val)

        s_test = self.predict_native(pipe, test)
        y_test = test["is_fraud"].to_numpy(dtype=np.int64)
        metrics = evaluator.metrics(y_test, s_test, thresholds)
        metrics["precision_at_1pct"] = precision_at_top_fraction(y_test, s_test, 0.01)
        metrics["score_psi"] = compute_score_psi(s_val, s_test)

        onnx_test = self.predict_onnx(onnx_path, test)
        max_diff = float(np.max(np.abs(s_test - onnx_test)))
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
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        return M03TrainResult(
            model_id=MODEL_ID,
            model_name=MODEL_NAME,
            feature_names=list(self.features),
            feature_schema_hash=FEATURE_SCHEMA_HASH,
            pipeline=pipe,
            thresholds=thresholds,
            metrics=metrics,
            onnx_path=onnx_path,
            onnx_max_abs_diff=max_diff,
            latency_ms=latency_ms,
        )
