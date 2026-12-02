"""Unit and reconciliation tests for the E-Commerce BI analytics pipeline."""

from __future__ import annotations

import pandas as pd
import pytest

from src.customer_analysis import (
    compute_customer_metrics,
    compute_pareto_analysis,
    summarize_customer_segments,
)
from src.data_cleaning import clean_sales_data, validate_sales_data
from src.data_generator import generate_synthetic_ecommerce_data
from src.feature_engineering import (
    apply_dashboard_filters,
    compute_core_kpis,
    engineer_features,
)
from src.sales_analysis import (
    compute_category_analysis,
    compute_monthly_sales,
    compute_quarterly_sales,
)


@pytest.fixture(scope="module")
def sample_raw_df() -> pd.DataFrame:
    return generate_synthetic_ecommerce_data(n_orders=2100, seed=42, inject_quality_issues=True)


@pytest.fixture(scope="module")
def featured_df(sample_raw_df: pd.DataFrame) -> pd.DataFrame:
    cleaned, _ = clean_sales_data(sample_raw_df)
    return engineer_features(cleaned)


def test_validation_detects_all_required_anomalies(sample_raw_df: pd.DataFrame) -> None:
    report = validate_sales_data(sample_raw_df)
    assert report.has_issues is True
    assert report.missing_dates >= 1
    assert report.missing_customer_ids >= 1
    assert report.invalid_prices >= 1
    assert report.non_positive_quantities >= 1
    assert report.exact_duplicate_rows >= 3
    assert report.duplicate_order_ids >= 3
    assert report.incorrect_amount_rows >= 2
    assert report.invalid_order_statuses >= 1


def test_cleaning_resolves_all_validation_issues(sample_raw_df: pd.DataFrame) -> None:
    cleaned, summary = clean_sales_data(sample_raw_df)
    post_report = validate_sales_data(cleaned)
    assert post_report.has_issues is False
    assert summary.cleaned_rows >= 2000
    assert summary.recalculated_amounts >= 2


def test_revenue_reconciliation_across_dimensions(featured_df: pd.DataFrame) -> None:
    kpis = compute_core_kpis(featured_df)
    total_rev = kpis["total_revenue"]

    cat_df = compute_category_analysis(featured_df)
    monthly_df = compute_monthly_sales(featured_df)
    quarterly_df = compute_quarterly_sales(featured_df)
    cust_df = compute_customer_metrics(featured_df)
    seg_df = summarize_customer_segments(cust_df)

    assert cat_df["revenue"].sum() == pytest.approx(total_rev, abs=0.05)
    assert monthly_df["revenue"].sum() == pytest.approx(total_rev, abs=0.05)
    assert quarterly_df["revenue"].sum() == pytest.approx(total_rev, abs=0.05)
    assert cust_df["total_spending"].sum() == pytest.approx(total_rev, abs=0.05)
    assert seg_df["total_revenue"].sum() == pytest.approx(total_rev, abs=0.05)


def test_cancelled_and_returned_excluded_from_recognized_revenue(featured_df: pd.DataFrame) -> None:
    kpis = compute_core_kpis(featured_df)
    cancelled_returned = featured_df.loc[featured_df["order_status"].isin(["Cancelled", "Returned"]), "amount"].sum()
    gross_all = featured_df["amount"].sum()
    assert kpis["total_revenue"] == pytest.approx(gross_all - cancelled_returned, abs=0.05)


def test_pareto_calculations_and_80_20_evaluation() -> None:
    # Case 1: Strict 80/20 holds (2 out of 10 customers drive 85% of revenue)
    skewed = pd.DataFrame(
        {
            "customer_id": [f"C{i}" for i in range(10)],
            "customer_name": [f"Cust {i}" for i in range(10)],
            "rfm_segment": ["VIP Customers"] * 2 + ["Regular Customers"] * 8,
            "total_spending": [500.0, 350.0] + [18.75] * 8,
            "total_orders": [5, 4] + [1] * 8,
            "avg_order_value": [100.0, 87.5] + [18.75] * 8,
            "recency_days": [5, 8] + [40] * 8,
        }
    )
    pareto_df, summary = compute_pareto_analysis(skewed)
    assert summary["top_10_pct_count"] == 1
    assert summary["top_10_pct_share"] == pytest.approx(50.0, abs=0.01)
    assert summary["top_20_pct_share"] == pytest.approx(85.0, abs=0.01)
    assert summary["strict_80_20_applies"] is True
    assert pareto_df["cumulative_revenue_pct"].iloc[-1] == pytest.approx(100.0, abs=0.01)

    # Case 2: Flat distribution where 80/20 does not hold
    flat = pd.DataFrame(
        {
            "customer_id": [f"C{i}" for i in range(10)],
            "customer_name": [f"Cust {i}" for i in range(10)],
            "rfm_segment": ["Regular Customers"] * 10,
            "total_spending": [100.0] * 10,
            "total_orders": [2] * 10,
            "avg_order_value": [50.0] * 10,
            "recency_days": [20] * 10,
        }
    )
    _, flat_summary = compute_pareto_analysis(flat)
    assert flat_summary["top_20_pct_share"] == pytest.approx(20.0, abs=0.01)
    assert flat_summary["strict_80_20_applies"] is False


def test_dashboard_filters_update_results_correctly(featured_df: pd.DataFrame) -> None:
    full_kpis = compute_core_kpis(featured_df)

    elec_only = apply_dashboard_filters(featured_df, categories=["Electronics"])
    elec_kpis = compute_core_kpis(elec_only)
    assert elec_only["category"].unique().tolist() == ["Electronics"]
    assert elec_kpis["total_revenue"] < full_kpis["total_revenue"]

    date_slice = apply_dashboard_filters(
        featured_df, start_date="2025-01-01", end_date="2025-12-31"
    )
    assert date_slice["year"].unique().tolist() == [2025]
    assert compute_core_kpis(date_slice)["total_revenue"] < full_kpis["total_revenue"]

    empty_slice = apply_dashboard_filters(featured_df, categories=[])
    assert empty_slice.empty
