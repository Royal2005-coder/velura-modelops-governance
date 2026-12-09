"""Unity Catalog / MLflow Model Registry Client (`velura_<env>.ml.<model_name>`, `@champion` / `@challenger`)."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from velura_modelops.gates.aws_s3_client import S3ClientConfig, build_s3_client, ensure_bucket_exists


def unity_catalog_model_name(env: str, model_name: str) -> str:
    """Return canonical three-level Unity Catalog model name: velura_<env>.ml.<model_name>."""
    if model_name.startswith(f"velura_{env}.ml."):
        return model_name
    return f"velura_{env}.ml.{model_name}"


@dataclass
class UnityCatalogModelRegistry:
    """Manages MLflow / Unity Catalog registration, aliases (@champion/@challenger), and S3 artifacts."""

    env: str = "dev"
    tracking_uri: str | None = None
    artifact_location: str | None = None
    s3_bucket: str = "velura-modelops-artifacts"
    s3_config: S3ClientConfig | None = None
    _client: MlflowClient = field(init=False, repr=False)

    def __post_init__(self) -> None:
        uri = self.tracking_uri or os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow_velura.db")
        self.tracking_uri = uri
        mlflow.set_tracking_uri(uri)
        self._client = MlflowClient(tracking_uri=uri)

    def _s3(self):
        return build_s3_client(self.s3_config)

    def full_name(self, model_name: str) -> str:
        return unity_catalog_model_name(self.env, model_name)

    def register_model_artifact(
        self,
        model_name: str,
        artifact_dir: Path,
        feature_schema_hash: str,
        metrics: dict[str, float],
        thresholds: dict[str, float],
        passed_gate: bool,
        git_commit: str = "HEAD",
        promote_champion_if_empty: bool = True,
        upload_to_s3: bool = True,
    ) -> dict[str, Any]:
        """Log artifacts, register version in MLflow/UC naming, assign @challenger/@champion, and mirror to S3."""
        uc_name = self.full_name(model_name)
        exp_name = f"velura_{self.env}_ml"
        if self._client.get_experiment_by_name(exp_name) is None:
            self._client.create_experiment(exp_name, artifact_location=self.artifact_location)
        mlflow.set_experiment(exp_name)

        onnx_file = artifact_dir / "model.onnx"
        digest = (
            "sha256:" + hashlib.sha256(onnx_file.read_bytes()).hexdigest()
            if onnx_file.exists()
            else "sha256:" + hashlib.sha256(uc_name.encode("utf-8")).hexdigest()
        )

        with mlflow.start_run(run_name=f"train_{model_name}") as run:
            mlflow.log_params(
                {
                    "uc_model_name": uc_name,
                    "feature_schema_hash": feature_schema_hash,
                    "git_commit": git_commit,
                    "model_version_digest": digest,
                }
            )
            clean_metrics = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
            mlflow.log_metrics(clean_metrics)
            mlflow.log_artifacts(str(artifact_dir), artifact_path="model_bundle")

            try:
                self._client.get_registered_model(uc_name)
            except MlflowException:
                self._client.create_registered_model(
                    uc_name,
                    tags={"catalog": f"velura_{self.env}", "schema": "ml", "governance": "velura_mrm"},
                )

            mv = self._client.create_model_version(
                name=uc_name,
                source=f"{run.info.artifact_uri}/model_bundle",
                run_id=run.info.run_id,
                tags={
                    "feature_schema_hash": feature_schema_hash,
                    "model_version_digest": digest,
                    "git_commit": git_commit,
                    "passed": str(passed_gate).lower(),
                    "t_low": str(thresholds.get("t_low", 0.0)),
                    "t_high": str(thresholds.get("t_high", 1.0)),
                },
            )

        version = str(mv.version)
        if passed_gate:
            self._client.set_registered_model_alias(uc_name, "challenger", version)
            if promote_champion_if_empty and self.version_of(model_name, "champion") is None:
                self._client.set_registered_model_alias(uc_name, "champion", version)

        s3_prefix = f"registry/{uc_name}/v{version}"
        if upload_to_s3:
            cfg = self.s3_config or S3ClientConfig.from_env()
            s3 = self._s3()
            ensure_bucket_exists(s3, self.s3_bucket, region=cfg.region_name)
            for item in sorted(artifact_dir.rglob("*")):
                if item.is_file():
                    rel = item.relative_to(artifact_dir).as_posix()
                    s3.put_object(Bucket=self.s3_bucket, Key=f"{s3_prefix}/{rel}", Body=item.read_bytes())
            manifest = {
                "uc_model_name": uc_name,
                "version": version,
                "model_version_digest": digest,
                "feature_schema_hash": feature_schema_hash,
                "git_commit": git_commit,
                "passed": passed_gate,
                "thresholds": thresholds,
                "metrics": clean_metrics,
            }
            s3.put_object(
                Bucket=self.s3_bucket,
                Key=f"{s3_prefix}/registry_manifest.json",
                Body=json.dumps(manifest, indent=2).encode("utf-8"),
                ContentType="application/json",
            )

        return {
            "uc_model_name": uc_name,
            "version": int(version),
            "run_id": run.info.run_id,
            "model_version_digest": digest,
            "passed": passed_gate,
            "s3_prefix": f"s3://{self.s3_bucket}/{s3_prefix}",
        }

    def version_of(self, model_name: str, alias: str) -> int | None:
        uc_name = self.full_name(model_name)
        try:
            mv = self._client.get_model_version_by_alias(uc_name, alias)
            return int(mv.version)
        except MlflowException:
            return None

    def set_alias(self, model_name: str, alias: str, version: int) -> None:
        uc_name = self.full_name(model_name)
        self._client.set_registered_model_alias(uc_name, alias, str(version))

    def get_version_tags(self, model_name: str, version: int) -> dict[str, str]:
        uc_name = self.full_name(model_name)
        mv = self._client.get_model_version(uc_name, str(version))
        return dict(mv.tags)
