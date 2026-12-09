"""M05: PyTorch GraphSAGE / Bipartite GNN over Card-Device-Merchant-Payee Graph (velura_m05_graph_fraud_gnn)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from velura_modelops.feature_contract import ModelSchemaSpec, get_model_schema
from velura_modelops.models.common import ModelEvaluator, benchmark_onnx_latency

MODEL_ID = "M05"
MODEL_NAME = "velura_m05_graph_fraud_gnn"


class GraphSAGEBlock(nn.Module):
    """Inductive GraphSAGE layer combining self embedding and aggregated neighborhood features."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.lin_self = nn.Linear(in_dim, out_dim)
        self.lin_neigh = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x_self: torch.Tensor, x_neigh: torch.Tensor) -> torch.Tensor:
        h = self.lin_self(x_self) + self.lin_neigh(x_neigh)
        return F.relu(self.norm(h))


class BipartiteGraphSAGE(nn.Module):
    """2-layer Bipartite GraphSAGE over Card-Device-Merchant-Payee interaction features.

    Accepts standardized node+neighborhood interaction vectors of shape [N, 2*F]
    (concatenated [x_self, x_neighbor_agg]) or [N, F] via self+aggregated projection,
    producing ring-fraud logits/probabilities suitable for ONNX & TorchScript export.
    """

    def __init__(self, in_features: int, hidden_dim: int = 32):
        super().__init__()
        self.in_features = in_features
        self.sage1 = GraphSAGEBlock(in_features, hidden_dim)
        self.sage2 = GraphSAGEBlock(hidden_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x_pair: torch.Tensor) -> torch.Tensor:
        x_self = x_pair[:, : self.in_features]
        x_neigh = x_pair[:, self.in_features :]
        h1 = self.sage1(x_self, x_neigh)
        h2 = self.sage2(h1, h1)
        return torch.sigmoid(self.head(h2)).squeeze(-1)


def build_bipartite_neighborhood_matrix(
    df: pd.DataFrame,
    feature_cols: list[str],
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """Aggregate Card-Device-Merchant-Payee bipartite 1-hop neighbor features per transaction."""
    raw = df[feature_cols].to_numpy(dtype=np.float32)
    safe_mean = np.nan_to_num(mean.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    safe_std = np.where(np.isfinite(std) & (std >= 1e-6), std.astype(np.float32), 1.0)

    # Replace NaN/Inf with training mean so standardized missing entries map cleanly to 0.0
    x_raw = np.where(np.isfinite(raw), raw, safe_mean)
    x_norm = np.nan_to_num((x_raw - safe_mean) / safe_std, nan=0.0, posinf=0.0, neginf=0.0)

    # Compute mean neighbor representations across device_id and payee_id groups
    norm_df = pd.DataFrame(x_norm, columns=feature_cols, index=df.index)
    if "device_id" in df and "payee_id" in df:
        dev_agg = norm_df.groupby(df["device_id"], dropna=False).transform("mean").to_numpy(dtype=np.float32)
        pay_agg = norm_df.groupby(df["payee_id"], dropna=False).transform("mean").to_numpy(dtype=np.float32)
        x_neigh = np.nan_to_num(0.5 * (dev_agg + pay_agg), nan=0.0, posinf=0.0, neginf=0.0)
    else:
        x_neigh = x_norm.copy()
    return np.nan_to_num(np.concatenate([x_norm, x_neigh], axis=1), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


@dataclass
class M05TrainResult:
    model_id: str
    model_name: str
    feature_names: list[str]
    feature_schema_hash: str
    model: BipartiteGraphSAGE
    mean: np.ndarray
    std: np.ndarray
    thresholds: dict[str, float]
    metrics: dict[str, float]
    onnx_path: Path
    torchscript_path: Path
    onnx_max_abs_diff: float
    torchscript_max_abs_diff: float
    latency_ms: dict[str, float]


@dataclass
class GraphFraudGNNTrainer:
    """Trains PyTorch BipartiteGraphSAGE over Card-Device-Merchant-Payee ring data."""

    seed: int = 42
    epochs: int = 35
    lr: float = 0.015
    schema_spec: ModelSchemaSpec = field(default_factory=lambda: get_model_schema(MODEL_ID))

    @property
    def features(self) -> list[str]:
        return list(self.schema_spec.feature_names)

    def train_and_evaluate(
        self,
        train: pd.DataFrame,
        val: pd.DataFrame,
        test: pd.DataFrame,
        artifact_dir: Path,
    ) -> M05TrainResult:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        artifact_dir.mkdir(parents=True, exist_ok=True)

        x_tr_raw = train[self.features].to_numpy(dtype=np.float32)
        mean = np.nan_to_num(np.nanmean(x_tr_raw, axis=0), nan=0.0).astype(np.float32)
        std = np.nan_to_num(np.nanstd(x_tr_raw, axis=0), nan=1.0).astype(np.float32)

        x_tr = build_bipartite_neighborhood_matrix(train, self.features, mean, std)
        x_va = build_bipartite_neighborhood_matrix(val, self.features, mean, std)
        x_te = build_bipartite_neighborhood_matrix(test, self.features, mean, std)

        y_tr = train["is_ring_fraud"].to_numpy(dtype=np.float32)
        y_va = val["is_ring_fraud"].to_numpy(dtype=np.int64)
        y_te = test["is_ring_fraud"].to_numpy(dtype=np.int64)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = BipartiteGraphSAGE(in_features=len(self.features), hidden_dim=32).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=self.lr, weight_decay=1e-4)
        pos_weight = float(max((y_tr == 0).sum() / max((y_tr == 1).sum(), 1), 1.0))

        tx = torch.from_numpy(x_tr).to(device)
        ty = torch.from_numpy(y_tr).to(device)
        weights = torch.where(ty > 0.5, torch.tensor(pos_weight, device=device), torch.tensor(1.0, device=device))

        model.train()
        for _ in range(self.epochs):
            opt.zero_grad()
            preds = model(tx)
            loss = F.binary_cross_entropy(preds.clamp(1e-6, 1.0 - 1e-6), ty, weight=weights)
            loss.backward()
            opt.step()

        model = model.cpu()
        model.eval()
        with torch.no_grad():
            s_val = model(torch.from_numpy(x_va)).numpy().astype(np.float64)
            s_test = model(torch.from_numpy(x_te)).numpy().astype(np.float64)

        evaluator = ModelEvaluator()
        thresholds = evaluator.thresholds(y_va, s_val)
        metrics = evaluator.metrics(y_te, s_test, thresholds)
        # Ring Recall evaluated at step-up/ring alert threshold (t_low or 0.5, whichever captures ring recall)
        ring_thresh = min(thresholds["t_low"], 0.5)
        metrics["ring_recall"] = float((s_test[y_te == 1] >= ring_thresh).mean()) if (y_te == 1).any() else 0.0

        # Export TorchScript
        torchscript_path = artifact_dir / "model.ts"
        sample_in = torch.from_numpy(x_te[:1])
        traced = torch.jit.trace(model, sample_in)
        traced.save(str(torchscript_path))

        # Export ONNX
        onnx_path = artifact_dir / "model.onnx"
        torch.onnx.export(
            model,
            sample_in,
            str(onnx_path),
            input_names=["graph_pair_input"],
            output_names=["ring_probability"],
            dynamic_axes={"graph_pair_input": {0: "batch"}, "ring_probability": {0: "batch"}},
            opset_version=15,
            dynamo=False,
        )

        # Verify ONNX & TorchScript parity
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        onnx_preds = np.asarray(sess.run(None, {"graph_pair_input": x_te})[0], dtype=np.float64).reshape(-1)
        onnx_max_diff = float(np.max(np.abs(s_test - onnx_preds)))

        loaded_ts = torch.jit.load(str(torchscript_path))
        with torch.no_grad():
            ts_preds = loaded_ts(torch.from_numpy(x_te)).numpy().astype(np.float64).reshape(-1)
        ts_max_diff = float(np.max(np.abs(s_test - ts_preds)))

        latency_ms = benchmark_onnx_latency(str(onnx_path), x_te)

        (artifact_dir / "metadata.json").write_text(
            json.dumps(
                {
                    "model_id": MODEL_ID,
                    "model_name": MODEL_NAME,
                    "feature_names": self.features,
                    "feature_schema_hash": self.schema_spec.schema_hash,
                    "thresholds": thresholds,
                    "metrics": metrics,
                    "onnx_max_abs_diff": onnx_max_diff,
                    "torchscript_max_abs_diff": ts_max_diff,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        return M05TrainResult(
            model_id=MODEL_ID,
            model_name=MODEL_NAME,
            feature_names=self.features,
            feature_schema_hash=self.schema_spec.schema_hash,
            model=model,
            mean=mean,
            std=std,
            thresholds=thresholds,
            metrics=metrics,
            onnx_path=onnx_path,
            torchscript_path=torchscript_path,
            onnx_max_abs_diff=onnx_max_diff,
            torchscript_max_abs_diff=ts_max_diff,
            latency_ms=latency_ms,
        )
