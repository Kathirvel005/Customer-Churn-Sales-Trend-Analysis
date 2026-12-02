"""Feature engineering, date extraction, and core business KPIs."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.data_cleaning import EXCLUDED_REVENUE_STATUSES


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar, revenue recognition, and gross/discount features."""
    enriched = df.copy()
    enriched["order_date"] = pd.to_datetime(enriched["order_date"])

    enriched["year"] = enriched["order_date"].dt.year
    enriched["month"] = enriched["order_date"].dt.month
    enriched["month_name"] = enriched["order_date"].dt.month_name()
    enriched["quarter"] = enriched["order_date"].dt.quarter
    enriched["year_quarter"] = enriched["year"].astype(str) + "-Q" + enriched["quarter"].astype(str)
    enriched["weekday"] = enriched["order_date"].dt.weekday
    enriched["weekday_name"] = enriched["order_date"].dt.day_name()
    enriched["week"] = enriched["order_date"].dt.isocalendar().week.astype(int)
    enriched["day"] = enriched["order_date"].dt.day
    enriched["is_weekend"] = enriched["weekday"] >= 5
    enriched["order_month"] = enriched["order_date"].dt.to_period("M").astype(str)

    # Consistent revenue recognition: exclude Cancelled and Returned orders
    enriched["is_recognized_sale"] = ~enriched["order_status"].isin(EXCLUDED_REVENUE_STATUSES)
    enriched["gross_amount"] = (enriched["quantity"] * enriched["unit_price"]).round(2)
    enriched["discount_amount"] = (enriched["gross_amount"] - enriched["amount"]).round(2)
    enriched["recognized_revenue"] = enriched["amount"].where(enriched["is_recognized_sale"], 0.0).round(2)

    return enriched


def get_recognized_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Return subset of orders eligible for recognized sales revenue."""
    if "is_recognized_sale" in df.columns:
        return df.loc[df["is_recognized_sale"]].copy()
    return df.loc[~df["order_status"].isin(EXCLUDED_REVENUE_STATUSES)].copy()


def compute_core_kpis(df: pd.DataFrame) -> dict[str, Any]:
    """Compute executive KPIs from recognized (non-cancelled/non-returned) orders,
    alongside total order counts and cancellation/return rates."""
    total_all_orders = int(df["order_id"].nunique())
    cancelled_orders = int((df["order_status"] == "Cancelled").sum())
    returned_orders = int((df["order_status"] == "Returned").sum())

    rec = get_recognized_orders(df)
    total_revenue = round(float(rec["amount"].sum()), 2)
    total_orders = int(rec["order_id"].nunique())
    total_customers = int(rec["customer_id"].nunique())
    total_quantity_sold = int(rec["quantity"].sum())
    average_order_value = round(total_revenue / total_orders, 2) if total_orders > 0 else 0.0
    revenue_per_customer = round(total_revenue / total_customers, 2) if total_customers > 0 else 0.0

    rev_per_cat = (
        rec.groupby("category", as_index=False)["amount"]
        .sum()
        .rename(columns={"amount": "revenue"})
        .sort_values("revenue", ascending=False)
    )
    rev_per_cat["revenue"] = rev_per_cat["revenue"].round(2)

    return {
        "total_revenue": total_revenue,
        "average_order_value": average_order_value,
        "total_orders": total_orders,
        "total_all_orders": total_all_orders,
        "cancelled_orders": cancelled_orders,
        "returned_orders": returned_orders,
        "cancellation_rate_pct": round((cancelled_orders / total_all_orders) * 100, 2) if total_all_orders else 0.0,
        "return_rate_pct": round((returned_orders / total_all_orders) * 100, 2) if total_all_orders else 0.0,
        "total_customers": total_customers,
        "total_quantity_sold": total_quantity_sold,
        "revenue_per_customer": revenue_per_customer,
        "revenue_per_category": rev_per_cat,
    }


def apply_dashboard_filters(
    df: pd.DataFrame,
    start_date: Any = None,
    end_date: Any = None,
    categories: list[str] | None = None,
    cities: list[str] | None = None,
    customer_segments: list[str] | None = None,
    order_statuses: list[str] | None = None,
) -> pd.DataFrame:
    """Filter featured order DataFrame consistently for interactive BI dashboards."""
    filtered = df.copy()
    if start_date is not None:
        filtered = filtered.loc[filtered["order_date"] >= pd.Timestamp(start_date)]
    if end_date is not None:
        filtered = filtered.loc[filtered["order_date"] <= pd.Timestamp(end_date)]
    if categories is not None and len(categories) > 0:
        filtered = filtered.loc[filtered["category"].isin(categories)]
    elif categories is not None:
        return filtered.iloc[0:0]
    if cities is not None and len(cities) > 0:
        filtered = filtered.loc[filtered["city"].isin(cities)]
    elif cities is not None:
        return filtered.iloc[0:0]
    if customer_segments is not None and len(customer_segments) > 0:
        filtered = filtered.loc[filtered["customer_segment"].isin(customer_segments)]
    elif customer_segments is not None:
        return filtered.iloc[0:0]
    if order_statuses is not None and len(order_statuses) > 0:
        filtered = filtered.loc[filtered["order_status"].isin(order_statuses)]
    elif order_statuses is not None:
        return filtered.iloc[0:0]
    return filtered.reset_index(drop=True)

