"""Tests for Dual-Plane Feature Contract, 63->34 Province Mapping & Log-and-Wait (AC5)."""

from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd

from velura_modelops.feature_contract import (
    CANONICAL_TIMEZONE,
    FEATURE_SCHEMA_HASH,
    FRAUD_MODEL_V1_FEATURES,
    FRAUD_MODEL_V1_SCHEMA,
    NO_DEVICE,
    DecisionJournalRecord,
    DelayedLabelRecord,
    build_log_and_wait_dataset,
    canonical_feature_snapshot_json,
    compute_feature_schema_hash,
    compute_fraud_request_features_df,
    count_distinct_units,
    get_model_schema,
    load_province_mapping,
    normalize_province,
    verify_zero_skew,
)


def test_pinned_feature_schema_hash_and_ordered_features() -> None:
    assert NO_DEVICE == "-"
    assert CANONICAL_TIMEZONE == "UTC"
    assert len(FRAUD_MODEL_V1_FEATURES) == 20
    assert FEATURE_SCHEMA_HASH == "1d096b978f0f8f1e5b44a3f3b1d24ac0f73c899c60828c410822a96691084cf8"
    computed = compute_feature_schema_hash("fraud_model_v1", "1.0.0", FRAUD_MODEL_V1_SCHEMA)
    assert computed == FEATURE_SCHEMA_HASH

    # Per-model schema hashes for M01-M06 must be deterministic 64-hex SHA-256 digests
    for mid in ("M01", "M02", "M03", "M04", "M05", "M06"):
        spec = get_model_schema(mid)
        assert len(spec.schema_hash) == 64
    assert get_model_schema("M01").schema_hash == FEATURE_SCHEMA_HASH
    assert get_model_schema("M03").schema_hash == FEATURE_SCHEMA_HASH
    assert get_model_schema("M04").schema_hash == FEATURE_SCHEMA_HASH
    assert get_model_schema("M02").schema_hash != FEATURE_SCHEMA_HASH
    assert get_model_schema("M05").schema_hash != FEATURE_SCHEMA_HASH
    assert get_model_schema("M06").schema_hash != FEATURE_SCHEMA_HASH


def test_province_mapping_63_to_34_units() -> None:
    mapping = load_province_mapping()
    unique_units = set(mapping.values())
    assert len(unique_units) == 34
    assert normalize_province("Binh Duong", mapping) == "Ho Chi Minh"
    assert normalize_province("Ba Ria-Vung Tau", mapping) == "Ho Chi Minh"
    assert normalize_province("Ha Giang", mapping) == "Tuyen Quang"
    assert normalize_province("Hai Duong", mapping) == "Hai Phong"
    assert count_distinct_units(["Binh Duong", "Ho Chi Minh", "ba_ria_vung_tau"], mapping) == 1


def test_compute_fraud_request_features_utc_and_aging() -> None:
    df = pd.DataFrame(
        [
            {
                "txn_count_30d": 10,
                "distinct_merchants_30d": 4,
                "avg_amount_90d": 500_000.0,
                "std_amount_90d": 100_000.0,
                "ecom_ratio_90d": 0.4,
                "foreign_txn_ratio_90d": 0.0,
                "dispute_count_180d": 0,
                "auth_count_10m": 3,
                "amount_sum_1h": 2_000_000,
                "distinct_merchants_1h": 2,
                "distinct_units_1h": 1,
                "rt_ts": "2026-05-01T04:55:00Z",  # 5 min old -> fresh for 10m and 1h
                "stats_ts": "2026-04-30T05:00:00Z",
                "card_issue_ts": "2025-05-01T05:00:00Z",
                "first_seen_ts": None,
                "amount_vnd": 1_500_000,
                "channel": "ecom",
                "currency": "VND",
                "auth_method": "3ds_otp",
                "request_ts": "2026-05-01T05:00:00Z",  # UTC hour 5 -> is_night = 1
            },
            {
                "txn_count_30d": 2,
                "distinct_merchants_30d": 2,
                "avg_amount_90d": np.nan,
                "std_amount_90d": np.nan,
                "ecom_ratio_90d": 0.0,
                "foreign_txn_ratio_90d": 0.0,
                "dispute_count_180d": 0,
                "auth_count_10m": 5,
                "amount_sum_1h": 9_000_000,
                "distinct_merchants_1h": 4,
                "distinct_units_1h": 2,
                "rt_ts": "2026-05-01T04:00:00Z",  # 2h old -> expired -> 0
                "stats_ts": "2026-04-29T06:00:00Z",
                "card_issue_ts": "2025-05-01T06:00:00Z",
                "first_seen_ts": "2026-01-01T00:00:00Z",
                "amount_vnd": 400_000,
                "channel": "pos",
                "currency": "USD",
                "auth_method": "chip_pin",
                "request_ts": "2026-05-01T06:00:00Z",  # UTC hour 6 -> is_night = 0
            },
        ]
    )
    out = compute_fraud_request_features_df(df)
    assert list(out.columns) == list(FRAUD_MODEL_V1_FEATURES)

    # Row 0: fresh rt, ecom new device, UTC hour 5 is_night=1, 3ds_otp=1
    assert out.loc[0, "auth_count_10m_now"] == 3
    assert out.loc[0, "amount_to_avg_ratio"] == 3.0
    assert out.loc[0, "is_new_device"] == 1
    assert out.loc[0, "is_night"] == 1
    assert out.loc[0, "is_otp"] == 1

    # Row 1: expired rt -> 0, NaN avg -> NaN ratio, UTC hour 6 -> is_night=0, USD -> is_foreign=1
    assert out.loc[1, "auth_count_10m_now"] == 0
    assert out.loc[1, "amount_sum_1h_now"] == 0
    assert np.isnan(out.loc[1, "amount_to_avg_ratio"])
    assert out.loc[1, "is_night"] == 0
    assert out.loc[1, "is_foreign"] == 1

    # Canonical snapshot + zero-skew check (including NaN -> None)
    row1_dict = out.iloc[1].to_dict()
    snap = canonical_feature_snapshot_json(row1_dict)
    assert '"amount_to_avg_ratio":null' in snap
    ok, mismatches = verify_zero_skew(snap, row1_dict, FEATURE_SCHEMA_HASH)
    assert ok and not mismatches

    # Tampered offline value > 1e-9 fails Zero-Skew Audit
    bad_row = dict(row1_dict)
    bad_row["amount"] = float(bad_row["amount"]) + 1e-5
    ok_bad, mismatches_bad = verify_zero_skew(snap, bad_row, FEATURE_SCHEMA_HASH)
    assert not ok_bad and len(mismatches_bad) == 1


def test_log_and_wait_dataset_builder_enforces_maturity_and_hash() -> None:
    base_feats = {f: 1.0 for f in FRAUD_MODEL_V1_FEATURES}
    base_feats["amount_to_avg_ratio"] = np.nan
    snap = canonical_feature_snapshot_json(base_feats)
    label_as_of = dt.date(2026, 8, 1)

    journals = [
        DecisionJournalRecord(
            auth_id="auth_mature",
            stan="000001",
            rrn="000000000001",
            card_id="card_001",
            decision="approve",
            score=0.05,
            model_version="1",
            model_version_digest="sha256:abc",
            git_commit="deadbeef",
            feature_schema_hash=FEATURE_SCHEMA_HASH,
            feature_snapshot_json=snap,
            created_at_utc=dt.datetime(2026, 5, 1, 10, 0, tzinfo=dt.UTC),
        ),
        DecisionJournalRecord(
            auth_id="auth_immature",
            stan="000002",
            rrn="000000000002",
            card_id="card_002",
            decision="approve",
            score=0.05,
            model_version="1",
            model_version_digest="sha256:abc",
            git_commit="deadbeef",
            feature_schema_hash=FEATURE_SCHEMA_HASH,
            feature_snapshot_json=snap,
            created_at_utc=dt.datetime(2026, 7, 15, 10, 0, tzinfo=dt.UTC),
        ),
        DecisionJournalRecord(
            auth_id="auth_bad_hash",
            stan="000003",
            rrn="000000000003",
            card_id="card_003",
            decision="approve",
            score=0.05,
            model_version="1",
            model_version_digest="sha256:abc",
            git_commit="deadbeef",
            feature_schema_hash="0" * 64,
            feature_snapshot_json=snap,
            created_at_utc=dt.datetime(2026, 5, 2, 10, 0, tzinfo=dt.UTC),
        ),
    ]
    labels = [
        DelayedLabelRecord(
            auth_id="auth_mature",
            transaction_id="txn_1",
            is_fraud=0,
            mature_at_utc=dt.datetime(2026, 6, 30, 0, 0, tzinfo=dt.UTC),
            label_as_of=label_as_of,
        ),
        DelayedLabelRecord(
            auth_id="auth_immature",
            transaction_id="txn_2",
            is_fraud=1,
            mature_at_utc=dt.datetime(2026, 9, 13, 0, 0, tzinfo=dt.UTC),
            label_as_of=label_as_of,
        ),
        DelayedLabelRecord(
            auth_id="auth_bad_hash",
            transaction_id="txn_3",
            is_fraud=1,
            mature_at_utc=dt.datetime(2026, 7, 1, 0, 0, tzinfo=dt.UTC),
            label_as_of=label_as_of,
        ),
    ]
    ds = build_log_and_wait_dataset(journals, labels, label_as_of=label_as_of)
    assert list(ds["auth_id"]) == ["auth_mature"]
    assert np.isnan(ds.loc[0, "amount_to_avg_ratio"])
    assert json.loads(snap)["amount_to_avg_ratio"] is None
