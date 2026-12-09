"""Dual-Plane Feature Contract & Log-and-Wait Dataset Builder (SPEC.md §3.3).

Guarantees 100% Zero Training-Serving Skew (AC5) across online serving (M2) and
offline training/reconciliation (M3).
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

NO_DEVICE = "-"
CANONICAL_TIMEZONE = "UTC"
ZERO_SKEW_TOLERANCE = 1e-9
MATURITY_DAYS = 60

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
DEFAULT_PROVINCE_MAPPING_PATH = DATA_DIR / "province_mapping.csv"

# Canonical Ordered Feature List (fraud_model_v1, 20 features)
FRAUD_MODEL_V1_SCHEMA: tuple[tuple[str, str], ...] = (
    ("txn_count_30d", "int64"),
    ("distinct_merchants_30d", "int64"),
    ("avg_amount_90d", "float64"),
    ("std_amount_90d", "float64"),
    ("ecom_ratio_90d", "float64"),
    ("foreign_txn_ratio_90d", "float64"),
    ("dispute_count_180d", "int64"),
    ("auth_count_10m_now", "int64"),
    ("amount_sum_1h_now", "int64"),
    ("distinct_merchants_1h_now", "int64"),
    ("distinct_units_1h_now", "int64"),
    ("days_since_last_active", "float64"),
    ("amount", "float64"),
    ("amount_to_avg_ratio", "float64"),
    ("days_since_card_issue", "float64"),
    ("is_new_device", "int64"),
    ("is_ecom", "int64"),
    ("is_foreign", "int64"),
    ("is_night", "int64"),
    ("is_otp", "int64"),
)

FRAUD_MODEL_V1_FEATURES: tuple[str, ...] = tuple(name for name, _ in FRAUD_MODEL_V1_SCHEMA)

# Pinned literal feature_schema_hash for fraud_model_v1 1.0.0
FEATURE_SCHEMA_HASH = "1d096b978f0f8f1e5b44a3f3b1d24ac0f73c899c60828c410822a96691084cf8"

# M02: ato_session_v1 (1.0.0)
ATO_SESSION_V1_SCHEMA: tuple[tuple[str, str], ...] = (
    ("cep_pattern_takeover", "int64"),
    ("cep_pattern_blocked_takeover", "int64"),
    ("cep_pattern_split_transfers", "int64"),
    ("failed_logins_before_reset", "int64"),
    ("has_password_reset", "int64"),
    ("has_new_payee", "int64"),
    ("biometric_failed_count", "int64"),
    ("is_new_device", "int64"),
    ("is_attacker_device", "int64"),
    ("is_mule_payee", "int64"),
    ("transfer_amount_vnd", "float64"),
    ("session_duration_s", "float64"),
    ("time_reset_to_transfer_s", "float64"),
    ("is_night_utc", "int64"),
)

# M05: graph_fraud_v1 (1.0.0)
GRAPH_FRAUD_V1_SCHEMA: tuple[tuple[str, str], ...] = (
    ("card_degree_devices", "float64"),
    ("card_degree_merchants", "float64"),
    ("device_degree_cards", "float64"),
    ("device_degree_payees", "float64"),
    ("payee_degree_cards", "float64"),
    ("payee_degree_devices", "float64"),
    ("shared_device_2hop_cards", "float64"),
    ("shared_payee_2hop_cards", "float64"),
    ("attacker_device_proximity", "float64"),
    ("mule_payee_proximity", "float64"),
    ("ring_density_score", "float64"),
    ("amount_log", "float64"),
)

# M06: calibration_meta_v1 (1.0.0)
CALIBRATION_META_V1_SCHEMA: tuple[tuple[str, str], ...] = (
    ("raw_score_m01", "float64"),
    ("raw_score_m02", "float64"),
    ("raw_score_m04", "float64"),
    ("raw_logit_m01", "float64"),
    ("is_ecom", "int64"),
    ("is_foreign", "int64"),
)


def compute_feature_schema_hash(
    feature_service: str,
    version: str,
    features: Sequence[tuple[str, str]],
) -> str:
    """Compute canonical SHA-256 hash for a feature service schema."""
    payload = {
        "feature_service": feature_service,
        "version": version,
        "features": [{"name": name, "dtype": dtype} for name, dtype in features],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


# Verify pinned literal matches computation at import time
assert compute_feature_schema_hash("fraud_model_v1", "1.0.0", FRAUD_MODEL_V1_SCHEMA) == FEATURE_SCHEMA_HASH


@dataclass(frozen=True)
class ModelSchemaSpec:
    model_id: str
    feature_service: str
    version: str
    schema: tuple[tuple[str, str], ...]
    schema_hash: str

    @property
    def feature_names(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.schema)


MODEL_FEATURE_SCHEMAS: dict[str, ModelSchemaSpec] = {
    "M01": ModelSchemaSpec(
        model_id="M01",
        feature_service="fraud_model_v1",
        version="1.0.0",
        schema=FRAUD_MODEL_V1_SCHEMA,
        schema_hash=FEATURE_SCHEMA_HASH,
    ),
    "M02": ModelSchemaSpec(
        model_id="M02",
        feature_service="ato_session_v1",
        version="1.0.0",
        schema=ATO_SESSION_V1_SCHEMA,
        schema_hash=compute_feature_schema_hash("ato_session_v1", "1.0.0", ATO_SESSION_V1_SCHEMA),
    ),
    "M03": ModelSchemaSpec(
        model_id="M03",
        feature_service="fraud_model_v1",
        version="1.0.0",
        schema=FRAUD_MODEL_V1_SCHEMA,
        schema_hash=FEATURE_SCHEMA_HASH,
    ),
    "M04": ModelSchemaSpec(
        model_id="M04",
        feature_service="fraud_model_v1",
        version="1.0.0",
        schema=FRAUD_MODEL_V1_SCHEMA,
        schema_hash=FEATURE_SCHEMA_HASH,
    ),
    "M05": ModelSchemaSpec(
        model_id="M05",
        feature_service="graph_fraud_v1",
        version="1.0.0",
        schema=GRAPH_FRAUD_V1_SCHEMA,
        schema_hash=compute_feature_schema_hash("graph_fraud_v1", "1.0.0", GRAPH_FRAUD_V1_SCHEMA),
    ),
    "M06": ModelSchemaSpec(
        model_id="M06",
        feature_service="calibration_meta_v1",
        version="1.0.0",
        schema=CALIBRATION_META_V1_SCHEMA,
        schema_hash=compute_feature_schema_hash("calibration_meta_v1", "1.0.0", CALIBRATION_META_V1_SCHEMA),
    ),
}


def get_model_schema(model_id: str) -> ModelSchemaSpec:
    """Return the ModelSchemaSpec for M01..M06."""
    key = model_id.upper()
    if key not in MODEL_FEATURE_SCHEMAS:
        raise KeyError(f"Unknown model_id {model_id!r}; expected one of {sorted(MODEL_FEATURE_SCHEMAS)}")
    return MODEL_FEATURE_SCHEMAS[key]


def _normalize_scalar(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating, float)):
        fval = float(val)
        if math.isnan(fval) or math.isinf(fval):
            return None
        return fval
    if isinstance(val, (np.bool_, bool)):
        return int(val)
    if pd.isna(val):
        return None
    return val


def canonical_feature_snapshot_json(
    features: Mapping[str, Any],
    feature_names: Sequence[str] = FRAUD_MODEL_V1_FEATURES,
) -> str:
    """Serialize ordered feature snapshot into canonical JSON matching SPEC.md §3.3."""
    ordered = {name: _normalize_scalar(features.get(name)) for name in feature_names}
    return json.dumps(ordered, sort_keys=True, separators=(",", ":"), allow_nan=False)


def parse_feature_snapshot_json(snapshot_json: str) -> dict[str, Any]:
    """Parse canonical feature_snapshot_json back to a Python dict."""
    data = json.loads(snapshot_json)
    if not isinstance(data, dict):
        raise TypeError("feature_snapshot_json must decode to a JSON object")
    return data


def load_province_mapping(mapping_path: Path = DEFAULT_PROVINCE_MAPPING_PATH) -> dict[str, str]:
    """Load 63 -> 34 Vietnam province/unit normalization mapping (Resolution 202/2025/QH15)."""
    mapping: dict[str, str] = {}
    with mapping_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            old_code = row["old_province_code"].strip()
            old_name = row["old_province_name"].strip()
            new_code = row["new_unit_code"].strip()
            new_name = row["new_unit_name"].strip()
            mapping[old_name] = new_name
            mapping[old_name.lower()] = new_name
            mapping[old_code] = new_name
            mapping[old_code.lower()] = new_name
            mapping[new_name] = new_name
            mapping[new_name.lower()] = new_name
            mapping[new_code] = new_name
            mapping[new_code.lower()] = new_name
    return mapping


def normalize_province(name_or_code: str, mapping: Mapping[str, str] | None = None) -> str:
    """Normalize any legacy or new province name/code to one of the 34 canonical unit names."""
    table = mapping if mapping is not None else load_province_mapping()
    key = name_or_code.strip()
    if key in table:
        return table[key]
    low = key.lower()
    if low in table:
        return table[low]
    return key


def count_distinct_units(locations: Iterable[str], mapping: Mapping[str, str] | None = None) -> int:
    """Count distinct normalized 34-unit locations."""
    table = mapping if mapping is not None else load_province_mapping()
    return len({normalize_province(loc, table) for loc in locations if loc})


def compute_fraud_request_features_df(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the 13 on-demand features and preserve the 7 daily stats in exact fraud_model_v1 order.

    Parity reference: card-fraud-platform/ml/feature_repo/fraud_features.py (UTC naive/aware safe).
    """
    utc = lambda s: pd.to_datetime(s, utc=True)
    out = pd.DataFrame(index=df.index)

    for col in (
        "txn_count_30d",
        "distinct_merchants_30d",
        "avg_amount_90d",
        "std_amount_90d",
        "ecom_ratio_90d",
        "foreign_txn_ratio_90d",
        "dispute_count_180d",
    ):
        if col in ("txn_count_30d", "distinct_merchants_30d", "dispute_count_180d"):
            out[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64") if df[col].isna().any() else df[col].astype("int64")
        else:
            out[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

    amount = pd.to_numeric(df["amount_vnd"], errors="coerce").astype("float64")
    avg = pd.to_numeric(df["avg_amount_90d"], errors="coerce").astype("float64")
    now = utc(df["request_ts"])
    ecom = df["channel"] == "ecom"

    age_s = (now - utc(df["rt_ts"])).dt.total_seconds()
    for name, window_s in (
        ("auth_count_10m", 600),
        ("amount_sum_1h", 3600),
        ("distinct_merchants_1h", 3600),
        ("distinct_units_1h", 3600),
    ):
        fresh = age_s.notna() & (age_s >= 0) & (age_s <= window_s)
        out[f"{name}_now"] = pd.to_numeric(df[name], errors="coerce").where(fresh, 0).fillna(0).astype("int64")

    out["days_since_last_active"] = ((now - utc(df["stats_ts"])).dt.total_seconds() / 86400.0).astype("float64")
    out["amount"] = amount
    out["amount_to_avg_ratio"] = (amount / avg.where(avg > 0)).astype("float64")
    out["days_since_card_issue"] = ((now - utc(df["card_issue_ts"])).dt.total_seconds() / 86400.0).astype("float64")
    out["is_new_device"] = (ecom & df["first_seen_ts"].isna()).astype("int64")
    out["is_ecom"] = ecom.astype("int64")
    out["is_foreign"] = (df["currency"] != "VND").astype("int64")
    out["is_night"] = (now.dt.hour < 6).astype("int64")
    out["is_otp"] = (df["auth_method"] == "3ds_otp").astype("int64")
    out = out.replace([np.inf, -np.inf], np.nan)
    return out[list(FRAUD_MODEL_V1_FEATURES)]


def verify_zero_skew(
    online_snapshot_json: str,
    offline_row: Mapping[str, Any],
    online_schema_hash: str,
    expected_schema_hash: str = FEATURE_SCHEMA_HASH,
    feature_names: Sequence[str] = FRAUD_MODEL_V1_FEATURES,
    tol: float = ZERO_SKEW_TOLERANCE,
) -> tuple[bool, list[str]]:
    """Verify exact online vs offline parity (Zero-Skew Audit AC5)."""
    mismatches: list[str] = []
    if online_schema_hash != expected_schema_hash:
        mismatches.append(
            f"feature_schema_hash mismatch: online={online_schema_hash} != expected={expected_schema_hash}"
        )
    online_map = parse_feature_snapshot_json(online_snapshot_json)
    for name in feature_names:
        on_val = _normalize_scalar(online_map.get(name))
        off_val = _normalize_scalar(offline_row.get(name))
        if on_val is None and off_val is None:
            continue
        if on_val is None or off_val is None:
            mismatches.append(f"{name}: online={on_val!r} != offline={off_val!r}")
            continue
        if isinstance(on_val, (int, float)) and isinstance(off_val, (int, float)):
            if abs(float(on_val) - float(off_val)) > tol:
                mismatches.append(f"{name}: abs({on_val} - {off_val}) > {tol}")
        elif on_val != off_val:
            mismatches.append(f"{name}: online={on_val!r} != offline={off_val!r}")
    return len(mismatches) == 0, mismatches


class DecisionJournalRecord(BaseModel):
    """Schema matching Unity Catalog `governance.decision_journal` (SPEC.md §3.3)."""

    auth_id: str
    stan: str
    rrn: str
    card_id: str
    decision: str
    score: float
    model_version: str
    model_version_digest: str
    git_commit: str
    feature_schema_hash: str
    feature_snapshot_json: str
    fallback: bool = False
    fallback_cause: str | None = None
    fineract_posting_id: str | None = None
    latency_ms: float = 0.0
    created_at_utc: dt.datetime
    channel: str = "ecom"
    currency: str = "VND"
    region: str = "Ho Chi Minh"


class DelayedLabelRecord(BaseModel):
    """Schema matching Unity Catalog `gold.delayed_labels` (`Log-and-Wait`, SPEC.md §3.3)."""

    auth_id: str
    transaction_id: str
    is_fraud: int = Field(ge=0, le=1)
    label_source: str = "chargeback_dispute_60d"
    dispute_reported_at_utc: dt.datetime | None = None
    mature_at_utc: dt.datetime
    label_as_of: dt.date


def build_log_and_wait_dataset(
    journal_records: Sequence[DecisionJournalRecord],
    delayed_labels: Sequence[DelayedLabelRecord],
    label_as_of: dt.date,
    maturity_days: int = MATURITY_DAYS,
    expected_schema_hash: str = FEATURE_SCHEMA_HASH,
    negative_rate: float = 1.0,
) -> pd.DataFrame:
    """Build offline training dataset via Log-and-Wait join of decision_journal + delayed_labels.

    Only records whose labels have matured as of `label_as_of` and whose `feature_schema_hash`
    matches `expected_schema_hash` are admitted.
    """
    if not (0.0 < negative_rate <= 1.0):
        raise ValueError("negative_rate must be in (0, 1]")

    label_by_auth = {lbl.auth_id: lbl for lbl in delayed_labels}
    cutoff_ts = dt.datetime.combine(
        label_as_of - dt.timedelta(days=maturity_days),
        dt.time(23, 59, 59),
        tzinfo=dt.UTC,
    )

    rows: list[dict[str, Any]] = []
    for rec in journal_records:
        if rec.feature_schema_hash != expected_schema_hash:
            continue
        lbl = label_by_auth.get(rec.auth_id)
        if lbl is None:
            continue
        mature_utc = lbl.mature_at_utc
        if mature_utc.tzinfo is None:
            mature_utc = mature_utc.replace(tzinfo=dt.UTC)
        created_utc = rec.created_at_utc
        if created_utc.tzinfo is None:
            created_utc = created_utc.replace(tzinfo=dt.UTC)
        if mature_utc.date() > label_as_of or created_utc > cutoff_ts:
            continue

        snap = parse_feature_snapshot_json(rec.feature_snapshot_json)
        if lbl.is_fraud == 0 and negative_rate < 1.0:
            h = int(hashlib.sha256(lbl.transaction_id.encode("utf-8")).hexdigest()[:8], 16)
            if (h % 1_000_000) >= int(negative_rate * 1_000_000):
                continue
            weight = 1.0 / negative_rate
        else:
            weight = 1.0

        row: dict[str, Any] = {
            "transaction_id": lbl.transaction_id,
            "auth_id": rec.auth_id,
            "card_id": rec.card_id,
            "event_timestamp": created_utc,
            "is_fraud": int(lbl.is_fraud),
            "sample_weight": float(weight),
            "channel": rec.channel,
            "currency": rec.currency,
            "region": normalize_province(rec.region),
            "feature_schema_hash": rec.feature_schema_hash,
        }
        for feat in FRAUD_MODEL_V1_FEATURES:
            val = snap.get(feat)
            row[feat] = np.nan if val is None else float(val)
        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values("event_timestamp", kind="mergesort").reset_index(drop=True)


def generate_synthetic_fraud_dataset(
    n_rows: int = 3600,
    start_date: dt.date = dt.date(2025, 1, 1),
    end_date: dt.date = dt.date(2026, 8, 31),
    seed: int = 42,
    attacker_devices: int = 50,
    mule_payees: int = 100,
) -> dict[str, Any]:
    """Generate deterministic banking dataset covering M01-M06 + Log-and-Wait journal/labels."""
    rng = np.random.default_rng(seed)
    prov_map = load_province_mapping()
    old_provinces = [
        "Ho Chi Minh", "Binh Duong", "Ba Ria-Vung Tau", "Ha Noi", "Da Nang",
        "Hai Phong", "Hai Duong", "Can Tho", "Soc Trang", "Bac Ninh",
    ]
    total_days = (end_date - start_date).days
    day_offsets = np.sort(rng.integers(0, max(total_days, 1), size=n_rows))
    hours = rng.integers(0, 24, size=n_rows)
    minutes = rng.integers(0, 60, size=n_rows)
    seconds = rng.integers(0, 60, size=n_rows)

    timestamps = [
        dt.datetime.combine(
            start_date + dt.timedelta(days=int(d)),
            dt.time(int(h), int(m), int(s)),
            tzinfo=dt.UTC,
        )
        for d, h, m, s in zip(day_offsets, hours, minutes, seconds)
    ]

    n_cards = max(120, n_rows // 12)
    card_ids = [f"card_{i:06d}" for i in rng.integers(0, n_cards, size=n_rows)]
    channels = rng.choice(["pos", "ecom", "atm"], size=n_rows, p=[0.45, 0.43, 0.12])
    currencies = np.where(
        (channels == "ecom") & (rng.random(n_rows) < 0.14),
        rng.choice(["USD", "SGD"], size=n_rows),
        "VND",
    )
    auth_methods = np.where(
        channels == "ecom",
        np.where(rng.random(n_rows) < 0.70, "3ds_otp", "3ds_app"),
        np.where(channels == "pos", "chip_pin", "pin"),
    )
    regions_raw = rng.choice(old_provinces, size=n_rows)
    regions_unit = [normalize_province(r, prov_map) for r in regions_raw]

    avg_amt = rng.lognormal(mean=13.3, sigma=0.75, size=n_rows)
    std_amt = avg_amt * rng.uniform(0.15, 0.55, size=n_rows)
    txn_count_30d = rng.poisson(lam=14, size=n_rows).astype("int64")
    distinct_merchants_30d = np.minimum(txn_count_30d, rng.poisson(lam=6, size=n_rows)).astype("int64")
    ecom_ratio_90d = np.clip(rng.beta(2.0, 3.0, size=n_rows), 0.0, 1.0)
    foreign_txn_ratio_90d = np.clip(rng.beta(0.6, 12.0, size=n_rows), 0.0, 1.0)
    dispute_count_180d = rng.choice([0, 1, 2], size=n_rows, p=[0.94, 0.05, 0.01]).astype("int64")

    # Introduce ~8% cold-start cards with NaN historical averages (tests NaN ONNX parity)
    cold_mask = rng.random(n_rows) < 0.08
    avg_amt_hist = avg_amt.copy()
    avg_amt_hist[cold_mask] = np.nan
    std_amt_hist = std_amt.copy()
    std_amt_hist[cold_mask] = np.nan

    is_ecom = (channels == "ecom").astype("int64")
    is_foreign = (currencies != "VND").astype("int64")
    is_night = np.array([1 if ts.hour < 6 else 0 for ts in timestamps], dtype="int64")
    is_otp = (auth_methods == "3ds_otp").astype("int64")

    auth_count_10m_now = rng.poisson(lam=0.4, size=n_rows).astype("int64")
    amount_sum_1h_now = (auth_count_10m_now * rng.uniform(200_000, 1_500_000, size=n_rows)).astype("int64")
    distinct_merchants_1h_now = np.minimum(auth_count_10m_now + 1, rng.poisson(lam=0.8, size=n_rows)).astype("int64")
    distinct_units_1h_now = np.where(rng.random(n_rows) < 0.04, 2, 1).astype("int64")
    days_since_last_active = rng.exponential(scale=4.5, size=n_rows)
    days_since_last_active[cold_mask] = np.nan
    days_since_card_issue = rng.uniform(15.0, 1400.0, size=n_rows)

    is_new_device = ((is_ecom == 1) & (rng.random(n_rows) < 0.14)).astype("int64")
    amount = avg_amt * rng.lognormal(mean=0.0, sigma=0.65, size=n_rows)

    # Fraud risk latent score
    amount_to_avg = np.where(np.isnan(avg_amt_hist) | (avg_amt_hist <= 0), 1.0, amount / avg_amt_hist)
    logit = (
        -6.2
        + 1.7 * is_ecom
        + 2.1 * is_foreign
        + 1.6 * is_night
        + 2.2 * is_new_device
        + 0.7 * np.clip(amount_to_avg - 1.5, 0.0, 6.0)
        + 0.8 * (auth_count_10m_now >= 2).astype(float)
        + 1.2 * (distinct_units_1h_now >= 2).astype(float)
        + 0.9 * (dispute_count_180d >= 1).astype(float)
        + 0.5 * is_otp
        + rng.normal(0.0, 0.35, size=n_rows)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    # Inject fraud patterns cleanly while maintaining ~1.5-2.5% base fraud rate in synthetic set
    is_fraud = (rng.random(n_rows) < np.clip(prob, 0.001, 0.92)).astype("int64")
    # Boost fraud rows' signal slightly to ensure strong discriminability for validation
    fraud_idx = is_fraud == 1
    amount[fraud_idx] *= rng.uniform(1.8, 3.8, size=fraud_idx.sum())
    auth_count_10m_now[fraud_idx] += rng.integers(1, 4, size=fraud_idx.sum())
    amount_to_avg_ratio = np.where(
        np.isnan(avg_amt_hist) | (avg_amt_hist <= 0),
        np.nan,
        amount / avg_amt_hist,
    )

    df = pd.DataFrame(
        {
            "transaction_id": [f"txn_{i:07d}" for i in range(n_rows)],
            "auth_id": [f"auth_{i:07d}" for i in range(n_rows)],
            "card_id": card_ids,
            "event_timestamp": timestamps,
            "txn_count_30d": txn_count_30d,
            "distinct_merchants_30d": distinct_merchants_30d,
            "avg_amount_90d": avg_amt_hist,
            "std_amount_90d": std_amt_hist,
            "ecom_ratio_90d": ecom_ratio_90d,
            "foreign_txn_ratio_90d": foreign_txn_ratio_90d,
            "dispute_count_180d": dispute_count_180d,
            "auth_count_10m_now": auth_count_10m_now,
            "amount_sum_1h_now": amount_sum_1h_now,
            "distinct_merchants_1h_now": distinct_merchants_1h_now,
            "distinct_units_1h_now": distinct_units_1h_now,
            "days_since_last_active": days_since_last_active,
            "amount": amount,
            "amount_to_avg_ratio": amount_to_avg_ratio,
            "days_since_card_issue": days_since_card_issue,
            "is_new_device": is_new_device,
            "is_ecom": is_ecom,
            "is_foreign": is_foreign,
            "is_night": is_night,
            "is_otp": is_otp,
            "channel": channels,
            "currency": currencies,
            "region": regions_unit,
            "is_fraud": is_fraud,
            "sample_weight": np.ones(n_rows, dtype="float64"),
        }
    )

    # Also build ATO session dataset (M02)
    n_ato = max(1200, n_rows // 2)
    ato_takeover = (rng.random(n_ato) < 0.04).astype("int64")
    ato_blocked = ((ato_takeover == 0) & (rng.random(n_ato) < 0.03)).astype("int64")
    ato_split = ((ato_takeover == 0) & (ato_blocked == 0) & (rng.random(n_ato) < 0.03)).astype("int64")
    ato_fraud = ((ato_takeover == 1) | (ato_split == 1) | ((ato_blocked == 1) & (rng.random(n_ato) < 0.45))).astype("int64")
    # Add realistic noise
    ato_fraud = np.where(rng.random(n_ato) < 0.015, 1, ato_fraud).astype("int64")
    ato_df = pd.DataFrame(
        {
            "session_id": [f"sess_{i:07d}" for i in range(n_ato)],
            "event_timestamp": timestamps[:n_ato] if n_ato <= len(timestamps) else (timestamps * 2)[:n_ato],
            "cep_pattern_takeover": ato_takeover,
            "cep_pattern_blocked_takeover": ato_blocked,
            "cep_pattern_split_transfers": ato_split,
            "failed_logins_before_reset": rng.poisson(0.2 + 2.2 * ato_fraud, size=n_ato).astype("int64"),
            "has_password_reset": np.where((ato_takeover | ato_blocked) == 1, 1, (rng.random(n_ato) < 0.02).astype("int64")),
            "has_new_payee": np.where((ato_takeover | ato_split) == 1, 1, (rng.random(n_ato) < 0.08).astype("int64")),
            "biometric_failed_count": np.where(ato_blocked == 1, rng.integers(1, 4, size=n_ato), rng.binomial(1, 0.04, size=n_ato)).astype("int64"),
            "is_new_device": np.where(ato_fraud == 1, (rng.random(n_ato) < 0.72).astype("int64"), (rng.random(n_ato) < 0.06).astype("int64")),
            "is_attacker_device": np.where(ato_fraud == 1, (rng.random(n_ato) < 0.55).astype("int64"), 0).astype("int64"),
            "is_mule_payee": np.where(ato_fraud == 1, (rng.random(n_ato) < 0.60).astype("int64"), 0).astype("int64"),
            "transfer_amount_vnd": np.where(
                ato_split == 1,
                rng.uniform(9_000_000, 9_999_999, size=n_ato),
                rng.lognormal(mean=14.0 + 1.4 * ato_fraud, sigma=0.8, size=n_ato),
            ),
            "session_duration_s": rng.uniform(25.0, 900.0, size=n_ato),
            "time_reset_to_transfer_s": np.where(ato_takeover == 1, rng.uniform(20.0, 480.0, size=n_ato), rng.uniform(300.0, 3600.0, size=n_ato)),
            "is_night_utc": np.where(ato_fraud == 1, (rng.random(n_ato) < 0.45).astype("int64"), (rng.random(n_ato) < 0.15).astype("int64")),
            "is_fraud": ato_fraud,
        }
    )

    # Also build bipartite Card-Device-Merchant-Payee graph dataset (M05)
    n_graph = max(1200, n_rows // 2)
    is_ring = (rng.random(n_graph) < 0.08).astype("int64")
    attacker_dev_ids = [f"atk_dev_{i:03d}" for i in range(attacker_devices)]
    mule_payee_ids = [f"mule_pay_{i:03d}" for i in range(mule_payees)]
    graph_df = pd.DataFrame(
        {
            "tx_id": [f"gtx_{i:07d}" for i in range(n_graph)],
            "card_id": [f"gcard_{rng.integers(0, 400):05d}" for _ in range(n_graph)],
            "device_id": [
                attacker_dev_ids[rng.integers(0, attacker_devices)] if r == 1 else f"legit_dev_{rng.integers(0, 600):05d}"
                for r in is_ring
            ],
            "merchant_id": [f"merch_{rng.integers(0, 250):04d}" for _ in range(n_graph)],
            "payee_id": [
                mule_payee_ids[rng.integers(0, mule_payees)] if r == 1 else f"legit_pay_{rng.integers(0, 800):05d}"
                for r in is_ring
            ],
            "card_degree_devices": np.where(is_ring == 1, rng.uniform(2.5, 7.0, size=n_graph), rng.uniform(1.0, 2.0, size=n_graph)),
            "card_degree_merchants": rng.uniform(1.0, 15.0, size=n_graph),
            "device_degree_cards": np.where(is_ring == 1, rng.uniform(4.0, 18.0, size=n_graph), rng.uniform(1.0, 2.2, size=n_graph)),
            "device_degree_payees": np.where(is_ring == 1, rng.uniform(3.0, 12.0, size=n_graph), rng.uniform(1.0, 2.0, size=n_graph)),
            "payee_degree_cards": np.where(is_ring == 1, rng.uniform(5.0, 25.0, size=n_graph), rng.uniform(1.0, 3.0, size=n_graph)),
            "payee_degree_devices": np.where(is_ring == 1, rng.uniform(3.0, 14.0, size=n_graph), rng.uniform(1.0, 2.5, size=n_graph)),
            "shared_device_2hop_cards": np.where(is_ring == 1, rng.uniform(5.0, 30.0, size=n_graph), rng.uniform(0.0, 2.0, size=n_graph)),
            "shared_payee_2hop_cards": np.where(is_ring == 1, rng.uniform(6.0, 35.0, size=n_graph), rng.uniform(0.0, 3.0, size=n_graph)),
            "attacker_device_proximity": np.where(is_ring == 1, rng.uniform(0.65, 1.0, size=n_graph), rng.uniform(0.0, 0.25, size=n_graph)),
            "mule_payee_proximity": np.where(is_ring == 1, rng.uniform(0.65, 1.0, size=n_graph), rng.uniform(0.0, 0.25, size=n_graph)),
            "ring_density_score": np.where(is_ring == 1, rng.uniform(0.55, 0.98, size=n_graph), rng.uniform(0.02, 0.30, size=n_graph)),
            "amount_log": np.log1p(np.where(is_ring == 1, rng.uniform(5e6, 4e7, size=n_graph), rng.uniform(1e5, 5e6, size=n_graph))),
            "is_ring_fraud": is_ring,
        }
    )

    return {
        "transactions": df,
        "ato_sessions": ato_df,
        "graph_transactions": graph_df,
        "attacker_devices": attacker_dev_ids,
        "mule_payees": mule_payee_ids,
    }
