"""Tests for Full Model Portfolio M01-M06, Colab Runner, Notebooks & Unity Catalog Registry."""

from __future__ import annotations

import os
from pathlib import Path

import nbformat
import pytest
from moto.server import ThreadedMotoServer

from velura_modelops.gates.aws_s3_client import S3ClientConfig, build_s3_client
from velura_modelops.models.colab_runner import (
    NOTEBOOK_SPECS,
    ColabOAuthMissingError,
    ColabRunner,
    LocalPortfolioRunner,
)
from velura_modelops.models.unity_catalog_registry import (
    UnityCatalogModelRegistry,
    unity_catalog_model_name,
)


def test_full_portfolio_m01_to_m06_training_and_onnx_parity(tmp_path: Path) -> None:
    res = LocalPortfolioRunner(seed=42, n_rows=2800).run_all(tmp_path / "artifacts")

    m01 = res["M01"]
    assert m01.onnx_max_abs_diff <= 1e-5
    assert m01.onnx_nan_max_abs_diff <= 1e-5
    assert m01.metrics["pr_auc"] >= 0.70
    assert m01.metrics["pr_auc"] >= m01.baseline_metrics["pr_auc"]
    assert m01.latency_ms["p95_latency_ms"] <= 50.0

    m02 = res["M02"]
    assert m02.onnx_max_abs_diff <= 1e-5
    assert m02.metrics["pr_auc"] >= 0.70
    assert m02.latency_ms["p95_latency_ms"] <= 50.0

    m03 = res["M03"]
    assert m03.onnx_max_abs_diff <= 1e-5
    assert m03.metrics["precision_at_1pct"] >= 0.15
    assert m03.metrics["score_psi"] <= 0.10

    m04 = res["M04"]
    assert m04.onnx_max_abs_diff <= 1e-5
    assert m04.onnx_nan_max_abs_diff <= 1e-5
    assert m04.metrics["pr_auc"] >= 0.70

    m05 = res["M05"]
    assert m05.onnx_max_abs_diff <= 1e-5
    assert m05.torchscript_max_abs_diff <= 1e-5
    assert m05.metrics["ring_recall"] >= 0.75
    assert m05.metrics["pr_auc"] >= 0.65

    m06 = res["M06"]
    assert m06.onnx_max_abs_diff <= 1e-5
    assert m06.metrics["ece"] <= 0.02
    assert m06.metrics["brier"] <= m06.metrics["uncalibrated_brier"]


def test_m05_nan_input_produces_finite_onnx_and_native_predictions(tmp_path: Path) -> None:
    import numpy as np
    import onnxruntime as ort
    import torch

    from velura_modelops.feature_contract import generate_synthetic_fraud_dataset
    from velura_modelops.models.m05_graph_fraud_gnn import (
        GraphFraudGNNTrainer,
        build_bipartite_neighborhood_matrix,
    )

    ds = generate_synthetic_fraud_dataset(n_rows=1400, seed=42)["graph_transactions"]
    n_g = len(ds)
    tr = ds.iloc[: int(n_g * 0.6)].copy()
    va = ds.iloc[int(n_g * 0.6) : int(n_g * 0.8)].copy()
    te = ds.iloc[int(n_g * 0.8) :].copy()

    trainer = GraphFraudGNNTrainer(seed=42)
    res = trainer.train_and_evaluate(tr, va, te, tmp_path / "m05_nan")

    nan_df = te.head(16).copy()
    for col in res.feature_names[:4]:
        nan_df.iloc[:8, nan_df.columns.get_loc(col)] = np.nan
    nan_df.iloc[8:12, nan_df.columns.get_loc(res.feature_names[0])] = np.inf

    x_nan = build_bipartite_neighborhood_matrix(nan_df, res.feature_names, res.mean, res.std)
    assert np.all(np.isfinite(x_nan))

    with torch.no_grad():
        native_preds = res.model(torch.from_numpy(x_nan)).numpy()
    sess = ort.InferenceSession(str(res.onnx_path), providers=["CPUExecutionProvider"])
    onnx_preds = sess.run(None, {"graph_pair_input": x_nan})[0].reshape(-1)

    assert np.all(np.isfinite(native_preds)) and np.all((native_preds >= 0.0) & (native_preds <= 1.0))
    assert np.all(np.isfinite(onnx_preds)) and np.all((onnx_preds >= 0.0) & (onnx_preds <= 1.0))
    assert float(np.max(np.abs(native_preds - onnx_preds))) <= 1e-5


def test_m06_isotonic_onnx_export_branch(tmp_path: Path) -> None:
    import numpy as np
    import onnxruntime as ort
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    from velura_modelops.models.m06_prob_calibrator import export_calibrator_onnx

    rng = np.random.default_rng(123)
    raw_scores = np.sort(rng.uniform(0.01, 0.99, size=200))
    y = (rng.random(200) < raw_scores).astype(np.int64)
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(raw_scores, y)
    platt = LogisticRegression().fit(np.column_stack([raw_scores] * 6), y)

    probe = np.linspace(0.0, 1.0, 50, dtype=np.float32)
    x_probe = np.column_stack([probe] * 6).astype(np.float32)
    onnx_path = export_calibrator_onnx(
        selected_method="isotonic_regression",
        platt_model=platt,
        isotonic_model=iso,
        n_features=6,
        sample_x=x_probe,
        onnx_path=tmp_path / "iso.onnx",
    )
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_preds = sess.run(None, {"float_input": x_probe})[0].reshape(-1)
    iso_preds = iso.predict(probe)
    assert float(np.max(np.abs(iso_preds - onnx_preds))) <= 1e-5


def test_colab_runner_fails_closed_without_oauth_and_notebooks_valid(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("COLAB_OAUTH_TOKEN", raising=False)
    runner = ColabRunner(
        colab_bin="colab",
        oauth_config_path=tmp_path / "nonexistent_oauth.json",
    )
    with pytest.raises(ColabOAuthMissingError, match="Colab"):
        runner.check_prerequisites()

    nb_dir = Path(__file__).resolve().parents[1] / "notebooks" / "colab"
    for spec in NOTEBOOK_SPECS.values():
        nb_path = nb_dir / spec["filename"]
        assert nb_path.exists(), f"Missing Colab notebook {nb_path}"
        nb = nbformat.read(str(nb_path), as_version=4)
        nbformat.validate(nb)
        assert nb.metadata.get("accelerator") == "GPU"


def test_unity_catalog_registry_with_aws_emulator_s3_and_tls_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    server = ThreadedMotoServer(ip_address="127.0.0.1", port=0)
    server.start()
    try:
        host, port = server._server.socket.getsockname()[:2]
        endpoint = f"http://{host}:{port}"

        original_ca = os.environ.get("AWS_CA_BUNDLE")
        monkeypatch.setenv("AWS_ENDPOINT_URL", endpoint)
        monkeypatch.setenv("VELURA_EMULATOR_CA_BUNDLE", str(tmp_path / "custom_emulator.pem"))

        res = LocalPortfolioRunner(seed=42, n_rows=1800).run_all(tmp_path / "artifacts")
        m01 = res["M01"]

        db_uri = f"sqlite:///{tmp_path / 'mlflow_test.db'}"
        reg = UnityCatalogModelRegistry(
            env="prod",
            tracking_uri=db_uri,
            artifact_location=(tmp_path / "mlruns").as_uri(),
            s3_bucket="velura-uc-registry-test",
            s3_config=S3ClientConfig(endpoint_url=endpoint, verify_tls=False),
        )
        assert reg.full_name(m01.model_name) == "velura_prod.ml.velura_m01_card_fraud_xgb"
        assert unity_catalog_model_name("stg", "velura_m02_ato_cep_classifier") == "velura_stg.ml.velura_m02_ato_cep_classifier"

        reg_info = reg.register_model_artifact(
            model_name=m01.model_name,
            artifact_dir=m01.onnx_path.parent,
            feature_schema_hash=m01.feature_schema_hash,
            metrics=m01.metrics,
            thresholds=m01.thresholds,
            passed_gate=True,
            git_commit="abc1234",
            upload_to_s3=True,
        )
        assert reg_info["version"] == 1
        assert reg.version_of(m01.model_name, "challenger") == 1
        assert reg.version_of(m01.model_name, "champion") == 1
        tags = reg.get_version_tags(m01.model_name, 1)
        assert tags["feature_schema_hash"] == m01.feature_schema_hash
        assert tags["passed"] == "true"

        s3 = build_s3_client(S3ClientConfig(endpoint_url=endpoint, verify_tls=False))
        objs = s3.list_objects_v2(Bucket="velura-uc-registry-test")
        keys = {o["Key"] for o in objs.get("Contents", [])}
        assert "registry/velura_prod.ml.velura_m01_card_fraud_xgb/v1/model.onnx" in keys
        assert "registry/velura_prod.ml.velura_m01_card_fraud_xgb/v1/registry_manifest.json" in keys

        # Global AWS_CA_BUNDLE must never be mutated by emulator client wrappers
        assert os.environ.get("AWS_CA_BUNDLE") == original_ca
    finally:
        server.stop()
