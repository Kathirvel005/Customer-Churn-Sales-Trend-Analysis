"""Data loading, inspection, validation, and cleaning utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any, Optional, Union

import numpy as np
import pandas as pd

REQUIRED_COLUMNS: tuple[str, ...] = (
    "order_id",
    "order_date",
    "customer_id",
    "customer_name",
    "gender",
    "age",
    "city",
    "state",
    "customer_segment",
    "product_id",
    "product_name",
    "category",
    "quantity",
    "unit_price",
    "discount",
    "amount",
    "payment_method",
    "order_status",
)

VALID_CATEGORIES: frozenset[str] = frozenset(
    {"Electronics", "Fashion", "Home & Kitchen", "Books", "Beauty", "Sports"}
)
VALID_ORDER_STATUSES: frozenset[str] = frozenset(
    {"Completed", "Shipped", "Cancelled", "Returned", "Pending"}
)
EXCLUDED_REVENUE_STATUSES: frozenset[str] = frozenset({"Cancelled", "Returned"})


@dataclass
class ValidationReport:
    """Structured summary of raw dataset validation checks."""

    total_rows: int
    missing_columns: list[str] = field(default_factory=list)
    missing_values_by_column: dict[str, int] = field(default_factory=dict)
    exact_duplicate_rows: int = 0
    duplicate_order_ids: int = 0
    missing_dates: int = 0
    invalid_dates: int = 0
    missing_customer_ids: int = 0
    invalid_prices: int = 0
    non_positive_quantities: int = 0
    invalid_discounts: int = 0
    incorrect_amount_rows: int = 0
    invalid_order_statuses: int = 0

    @property
    def has_issues(self) -> bool:
        return any(
            [
                bool(self.missing_columns),
                sum(self.missing_values_by_column.values()) > 0,
                self.exact_duplicate_rows > 0,
                self.duplicate_order_ids > 0,
                self.missing_dates > 0,
                self.invalid_dates > 0,
                self.missing_customer_ids > 0,
                self.invalid_prices > 0,
                self.non_positive_quantities > 0,
                self.invalid_discounts > 0,
                self.incorrect_amount_rows > 0,
                self.invalid_order_statuses > 0,
            ]
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_rows": self.total_rows,
            "missing_columns": self.missing_columns,
            "missing_values_by_column": self.missing_values_by_column,
            "exact_duplicate_rows": self.exact_duplicate_rows,
            "duplicate_order_ids": self.duplicate_order_ids,
            "missing_dates": self.missing_dates,
            "invalid_dates": self.invalid_dates,
            "missing_customer_ids": self.missing_customer_ids,
            "invalid_prices": self.invalid_prices,
            "non_positive_quantities": self.non_positive_quantities,
            "invalid_discounts": self.invalid_discounts,
            "incorrect_amount_rows": self.incorrect_amount_rows,
            "invalid_order_statuses": self.invalid_order_statuses,
        }


@dataclass
class CleaningSummary:
    """Audit log describing actions taken during data cleaning."""

    raw_rows: int
    cleaned_rows: int
    exact_duplicates_removed: int = 0
    duplicate_order_ids_removed: int = 0
    dropped_missing_critical: int = 0
    dropped_invalid_numeric: int = 0
    dropped_invalid_status: int = 0
    imputed_missing_fields: dict[str, int] = field(default_factory=dict)
    recalculated_amounts: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_rows": self.raw_rows,
            "cleaned_rows": self.cleaned_rows,
            "rows_removed_total": self.raw_rows - self.cleaned_rows,
            "exact_duplicates_removed": self.exact_duplicates_removed,
            "duplicate_order_ids_removed": self.duplicate_order_ids_removed,
            "dropped_missing_critical": self.dropped_missing_critical,
            "dropped_invalid_numeric": self.dropped_invalid_numeric,
            "dropped_invalid_status": self.dropped_invalid_status,
            "imputed_missing_fields": self.imputed_missing_fields,
            "recalculated_amounts": self.recalculated_amounts,
        }


def load_sales_data(source: Union[str, Path, IO[bytes], IO[str]]) -> pd.DataFrame:
    """Load an e-commerce CSV dataset from a file path or uploaded file buffer."""
    df = pd.read_csv(source)
    # Normalize column names if an external CSV has minor casing/whitespace differences
    df.columns = [str(c).strip() for c in df.columns]
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    return df


def inspect_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Return structural metadata and summary statistics for EDA."""
    return {
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "head": df.head(5),
        "tail": df.tail(5),
        "missing_counts": df.isna().sum().to_dict(),
        "missing_pct": (df.isna().mean() * 100).round(2).to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_order_ids": int(df["order_id"].duplicated().sum()) if "order_id" in df.columns else 0,
        "describe_numeric": df.describe(include=[np.number]),
        "describe_categorical": df.describe(include=["object", "category"]),
    }


def validate_sales_data(df: pd.DataFrame, amount_tolerance: float = 0.05) -> ValidationReport:
    """Run all data-quality validation checks on a raw sales DataFrame."""
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        return ValidationReport(total_rows=len(df), missing_columns=missing_cols)

    missing_by_col = {col: int(cnt) for col, cnt in df.isna().sum().items() if cnt > 0}
    exact_dups = int(df.duplicated().sum())
    dup_order_ids = int(df["order_id"].dropna().duplicated().sum())

    missing_dates = int(df["order_date"].isna().sum())
    parsed_dates = pd.to_datetime(df["order_date"], errors="coerce")
    invalid_dates = int((parsed_dates.isna() & df["order_date"].notna()).sum())

    missing_cust = int(df["customer_id"].isna().sum())

    unit_price = pd.to_numeric(df["unit_price"], errors="coerce")
    quantity = pd.to_numeric(df["quantity"], errors="coerce")
    discount = pd.to_numeric(df["discount"], errors="coerce")
    amount = pd.to_numeric(df["amount"], errors="coerce")

    invalid_prices = int((unit_price.isna() | (unit_price <= 0)).sum())
    non_pos_qty = int((quantity.isna() | (quantity <= 0)).sum())
    invalid_discounts = int((discount.isna() | (discount < 0) | (discount >= 1)).sum())

    expected_amount = (quantity * unit_price * (1.0 - discount)).round(2)
    valid_calc_mask = unit_price.notna() & quantity.notna() & discount.notna() & amount.notna() & (unit_price > 0) & (quantity > 0)
    incorrect_amounts = int((valid_calc_mask & ((amount - expected_amount).abs() > amount_tolerance)).sum())

    invalid_statuses = int((~df["order_status"].isin(VALID_ORDER_STATUSES)).sum())

    return ValidationReport(
        total_rows=len(df),
        missing_columns=missing_cols,
        missing_values_by_column=missing_by_col,
        exact_duplicate_rows=exact_dups,
        duplicate_order_ids=dup_order_ids,
        missing_dates=missing_dates,
        invalid_dates=invalid_dates,
        missing_customer_ids=missing_cust,
        invalid_prices=invalid_prices,
        non_positive_quantities=non_pos_qty,
        invalid_discounts=invalid_discounts,
        incorrect_amount_rows=incorrect_amounts,
        invalid_order_statuses=invalid_statuses,
    )


def clean_sales_data(
    df: pd.DataFrame,
    amount_tolerance: float = 0.05,
) -> tuple[pd.DataFrame, CleaningSummary]:
    """Validate and clean raw e-commerce sales records deterministically.

    Cleaning rules:
    1. Remove exact duplicate rows and duplicate order_id rows (keeping first).
    2. Parse order_date; drop rows missing order_id, order_date, customer_id, or product_id.
    3. Drop rows with non-positive unit_price/quantity or invalid discount (<0 or >=1).
    4. Drop rows with unrecognized order_status values.
    5. Impute non-critical missing demographic/segment fields (city, state, gender,
       customer_segment, age) using safe mode/median values so valid order revenue is preserved.
    6. Recalculate any `amount` values that deviate from `round(quantity * unit_price * (1 - discount), 2)`.
    """
    raw_rows = len(df)
    cleaned = df.copy()

    # Trim string columns
    for col in cleaned.select_dtypes(include=["object"]).columns:
        cleaned[col] = cleaned[col].where(cleaned[col].isna(), cleaned[col].astype(str).str.strip())

    # 1. Exact duplicates & duplicate order_ids
    before = len(cleaned)
    cleaned = cleaned.drop_duplicates()
    exact_dups_removed = before - len(cleaned)

    before = len(cleaned)
    cleaned = cleaned.drop_duplicates(subset=["order_id"], keep="first")
    dup_ids_removed = before - len(cleaned)

    # 2. Critical identifiers and date parsing
    cleaned["order_date"] = pd.to_datetime(cleaned["order_date"], errors="coerce")
    critical_mask = (
        cleaned["order_id"].notna()
        & cleaned["order_date"].notna()
        & cleaned["customer_id"].notna()
        & cleaned["product_id"].notna()
    )
    dropped_critical = int((~critical_mask).sum())
    cleaned = cleaned.loc[critical_mask].copy()

    # 3. Numeric coercion and range checks
    for num_col in ("quantity", "unit_price", "discount", "amount", "age"):
        cleaned[num_col] = pd.to_numeric(cleaned[num_col], errors="coerce")

    numeric_valid_mask = (
        cleaned["unit_price"].notna()
        & (cleaned["unit_price"] > 0)
        & cleaned["quantity"].notna()
        & (cleaned["quantity"] > 0)
        & cleaned["discount"].notna()
        & (cleaned["discount"] >= 0)
        & (cleaned["discount"] < 1)
    )
    dropped_numeric = int((~numeric_valid_mask).sum())
    cleaned = cleaned.loc[numeric_valid_mask].copy()
    cleaned["quantity"] = cleaned["quantity"].astype(int)

    # 4. Order status validation
    status_mask = cleaned["order_status"].isin(VALID_ORDER_STATUSES)
    dropped_status = int((~status_mask).sum())
    cleaned = cleaned.loc[status_mask].copy()

    # 5. Impute non-critical missing fields
    imputed: dict[str, int] = {}
    for cat_col, fallback in (
        ("city", "Unknown"),
        ("state", "Unknown"),
        ("gender", "Unknown"),
        ("customer_segment", "Consumer"),
        ("payment_method", "Credit Card"),
    ):
        n_miss = int(cleaned[cat_col].isna().sum())
        if n_miss > 0:
            mode_vals = cleaned[cat_col].dropna().mode()
            fill_val = str(mode_vals.iloc[0]) if not mode_vals.empty else fallback
            cleaned[cat_col] = cleaned[cat_col].fillna(fill_val)
            imputed[cat_col] = n_miss

    age_miss = int(cleaned["age"].isna().sum())
    if age_miss > 0:
        median_age = int(round(cleaned["age"].median())) if cleaned["age"].notna().any() else 35
        cleaned["age"] = cleaned["age"].fillna(median_age)
        imputed["age"] = age_miss
    cleaned["age"] = cleaned["age"].astype(int)

    # 6. Recalculate incorrect or missing amounts
    expected_amount = (cleaned["quantity"] * cleaned["unit_price"] * (1.0 - cleaned["discount"])).round(2)
    mismatch_mask = cleaned["amount"].isna() | ((cleaned["amount"] - expected_amount).abs() > amount_tolerance)
    recalculated_count = int(mismatch_mask.sum())
    if recalculated_count > 0:
        cleaned.loc[mismatch_mask, "amount"] = expected_amount.loc[mismatch_mask]
    cleaned["amount"] = cleaned["amount"].round(2)

    cleaned = cleaned.sort_values(["order_date", "order_id"]).reset_index(drop=True)

    summary = CleaningSummary(
        raw_rows=raw_rows,
        cleaned_rows=len(cleaned),
        exact_duplicates_removed=exact_dups_removed,
        duplicate_order_ids_removed=dup_ids_removed,
        dropped_missing_critical=dropped_critical,
        dropped_invalid_numeric=dropped_numeric,
        dropped_invalid_status=dropped_status,
        imputed_missing_fields=imputed,
        recalculated_amounts=recalculated_count,
    )
    return cleaned, summary
