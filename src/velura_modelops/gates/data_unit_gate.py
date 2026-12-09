"""Gate 1: Data & Unit CI/CT Gate (60-day embargo TimeSplitter + DataValidator)."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from velura_modelops.feature_contract import FEATURE_SCHEMA_HASH, FRAUD_MODEL_V1_FEATURES

MATURITY_DAYS = 60
FIRST_DAY = dt.date(2024, 1, 1)

LABEL_RATE_DEFAULT: dict[str, tuple[float, float]] = {
    "train": (0.0005, 0.40),
    "val": (0.0005, 0.15),
    "test": (0.0005, 0.15),
}

DEFAULT_MAX_NULL = 0.05
MAX_NULL: dict[str, float] = {
    "avg_amount_90d": 0.30,
    "std_amount_90d": 0.30,
    "ecom_ratio_90d": 0.30,
    "foreign_txn_ratio_90d": 0.30,
    "txn_count_30d": 0.30,
    "distinct_merchants_30d": 0.30,
    "dispute_count_180d": 0.30,
    "amount_to_avg_ratio": 0.30,
    "days_since_last_active": 0.30,
    "days_since_card_issue": 0.01,
}
MAX_ALL_NULL = 0.999


@dataclass(frozen=True)
class TimeSplitter:
    """Time-based split with 60-day embargo gaps matching card-fraud-platform/ml/fraud_ml/split.py."""

    label_as_of: dt.date
    eval_days: int = 60
    gap_days: int = MATURITY_DAYS

    @property
    def mature_end(self) -> dt.date:
        return self.label_as_of - dt.timedelta(days=MATURITY_DAYS)

    def windows(self) -> dict[str, tuple[dt.date, dt.date]]:
        d = dt.timedelta
        test = (self.mature_end - d(self.eval_days), self.mature_end)
        val = (test[0] - d(self.gap_days + self.eval_days), test[0] - d(self.gap_days))
        train = (FIRST_DAY, val[0] - d(self.gap_days))
        if train[1] <= train[0]:
            raise ValueError(f"label_as_of {self.label_as_of} leaves no training days")
        return {"train": train, "val": val, "test": test}

    def assign_splits(self, df: pd.DataFrame, ts_col: str = "event_timestamp") -> pd.DataFrame:
        """Assign 'train', 'val', 'test' or None (embargo gap / immature) to rows."""
        out = df.copy()
        days = pd.to_datetime(out[ts_col], utc=True).dt.date
        win = self.windows()
        split_col = pd.Series([None] * len(out), index=out.index, dtype="object")
        for name, (start, end) in win.items():
            mask = (days >= start) & (days < end)
            split_col = split_col.where(~mask, name)
        out["split"] = split_col
        return out[out["split"].notna()].copy()

    def check(self, days_by_split: dict[str, tuple[dt.date, dt.date]]) -> None:
        w = self.windows()
        for name, (lo, hi) in days_by_split.items():
            assert w[name][0] <= lo and hi < w[name][1], f"{name} rows {lo}..{hi} outside {w[name]}"
        assert days_by_split["train"][1] + dt.timedelta(days=self.gap_days) <= days_by_split["val"][0]
        assert days_by_split["val"][1] + dt.timedelta(days=self.gap_days) <= days_by_split["test"][0]


@dataclass
class DataValidator:
    """Validates keys, schema, numeric types, null shares, volume, and label rates per split."""

    features: list[str] = field(default_factory=lambda: list(FRAUD_MODEL_V1_FEATURES))
    key_col: str = "transaction_id"
    label_col: str = "is_fraud"
    label_rates: dict[str, tuple[float, float]] = field(default_factory=lambda: dict(LABEL_RATE_DEFAULT))
    results: list[dict[str, Any]] = field(default_factory=list)

    def _check(self, name: str, ok: bool, detail: Any) -> None:
        self.results.append({"check": name, "ok": bool(ok), "detail": detail})

    def validate(self, df: pd.DataFrame) -> list[dict[str, Any]]:
        self.results.clear()
        if self.key_col in df:
            dup = int(df[self.key_col].duplicated().sum())
            self._check(f"keys: {self.key_col} unique", dup == 0, dup)
        else:
            self._check(f"keys: {self.key_col} present", False, "missing")

        missing = [f for f in self.features if f not in df]
        self._check("schema: features present", not missing, missing)

        for f in (f for f in self.features if f in df):
            self._check(f"schema: {f} numeric", pd.api.types.is_numeric_dtype(df[f]), str(df[f].dtype))
            null_share = float(df[f].isna().mean())
            limit = min(MAX_NULL.get(f, DEFAULT_MAX_NULL), MAX_ALL_NULL)
            self._check(f"nulls: {f} <= {limit:.0%}", null_share <= limit, round(null_share, 4))

        if "split" in df and self.label_col in df:
            for split_name, (lo, hi) in self.label_rates.items():
                part = df[df["split"] == split_name]
                rate = float(part[self.label_col].mean()) if len(part) else 0.0
                frauds = int(part[self.label_col].sum()) if len(part) else 0
                self._check(
                    f"volume: {split_name} rows and frauds",
                    len(part) > 0 and frauds > 0,
                    {"rows": len(part), "frauds": frauds},
                )
                self._check(
                    f"labels: {split_name} fraud rate in [{lo}, {hi}]",
                    lo <= rate <= hi,
                    round(rate, 5),
                )
        return self.results

    def raise_if_failed(self) -> None:
        failed = [r for r in self.results if not r["ok"]]
        if failed:
            raise ValueError(f"{len(failed)} of {len(self.results)} data checks failed: {failed}")


def run_data_unit_gate(
    df: pd.DataFrame,
    features: list[str] | None = None,
    schema_hash: str = FEATURE_SCHEMA_HASH,
    expected_schema_hash: str = FEATURE_SCHEMA_HASH,
    key_col: str = "transaction_id",
    label_col: str = "is_fraud",
) -> dict[str, Any]:
    """Execute Gate 1 (Data & Unit CI/CT Gate) and return structured report."""
    feat_list = features or list(FRAUD_MODEL_V1_FEATURES)
    validator = DataValidator(features=feat_list, key_col=key_col, label_col=label_col)
    checks = validator.validate(df)
    hash_ok = schema_hash == expected_schema_hash
    checks.append(
        {
            "check": "contract: feature_schema_hash pinned match",
            "ok": hash_ok,
            "detail": {"actual": schema_hash, "expected": expected_schema_hash},
        }
    )
    passed = all(c["ok"] for c in checks)
    return {
        "gate": "Gate_1_Data_Unit_CICT",
        "passed": passed,
        "total_checks": len(checks),
        "failed_checks": [c for c in checks if not c["ok"]],
        "checks": checks,
    }
