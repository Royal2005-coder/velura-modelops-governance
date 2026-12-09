"""Client-scoped AWS S3 / aws-emulator helper (SPEC.md §2.2).

Never mutates global proxy AWS_CA_BUNDLE; overrides AWS_CA_BUNDLE only inside
client/subprocess scope when VELURA_EMULATOR_CA_BUNDLE is provided.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError


@dataclass(frozen=True)
class S3ClientConfig:
    endpoint_url: str | None = None
    region_name: str = "us-east-1"
    aws_access_key_id: str = "test"
    aws_secret_access_key: str = "test"
    emulator_ca_bundle: str | None = None
    verify_tls: bool | str = True

    @classmethod
    def from_env(cls) -> S3ClientConfig:
        endpoint = os.environ.get("AWS_ENDPOINT_URL")
        emulator_ca = os.environ.get("VELURA_EMULATOR_CA_BUNDLE")
        verify: bool | str = emulator_ca if emulator_ca else True
        if endpoint and endpoint.startswith("http://"):
            verify = False
        return cls(
            endpoint_url=endpoint,
            region_name=os.environ.get("AWS_DEFAULT_REGION", "us-east-1"),
            aws_access_key_id=os.environ.get("AWS_ACCESS_KEY_ID", "test"),
            aws_secret_access_key=os.environ.get("AWS_SECRET_ACCESS_KEY", "test"),
            emulator_ca_bundle=emulator_ca,
            verify_tls=verify,
        )


def build_s3_client(config: S3ClientConfig | None = None):
    """Build a boto3 S3 client scoped to AWS_ENDPOINT_URL & VELURA_EMULATOR_CA_BUNDLE."""
    cfg = config or S3ClientConfig.from_env()
    is_local = bool(
        cfg.endpoint_url
        and ("127.0.0.1" in cfg.endpoint_url or "localhost" in cfg.endpoint_url or "[::1]" in cfg.endpoint_url)
    )
    boto_cfg = Config(
        s3={"addressing_style": "path"},
        proxies={} if is_local else None,
    )
    return boto3.client(
        "s3",
        endpoint_url=cfg.endpoint_url,
        region_name=cfg.region_name,
        aws_access_key_id=cfg.aws_access_key_id,
        aws_secret_access_key=cfg.aws_secret_access_key,
        verify=cfg.verify_tls,
        config=boto_cfg,
    )


@contextmanager
def emulator_subprocess_env() -> Iterator[dict[str, str]]:
    """Return a copy of os.environ with AWS_CA_BUNDLE scoped ONLY to the child env."""
    env = dict(os.environ)
    emulator_ca = env.get("VELURA_EMULATOR_CA_BUNDLE")
    if emulator_ca:
        env["AWS_CA_BUNDLE"] = emulator_ca
    yield env


def ensure_bucket_exists(s3_client, bucket: str, region: str = "us-east-1") -> None:
    """Create S3 bucket idempotently if absent."""
    try:
        s3_client.head_bucket(Bucket=bucket)
    except ClientError:
        kwargs = {"Bucket": bucket}
        if region != "us-east-1":
            kwargs["CreateBucketConfiguration"] = {"LocationConstraint": region}
        s3_client.create_bucket(**kwargs)
