"""Sales trend, seasonality, and product/category performance analysis."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.feature_engineering import get_recognized_orders

WEEKDAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def compute_monthly_sales(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate monthly revenue, order count, AOV, units sold, and MoM growth %."""
    rec = get_recognized_orders(df)
    if rec.empty:
        return pd.DataFrame(
            columns=[
                "order_month",
                "year",
                "month",
                "month_name",
                "revenue",
                "order_count",
                "quantity_sold",
                "avg_order_value",
                "mom_growth_pct",
            ]
        )

    monthly = (
        rec.groupby(["order_month", "year", "month", "month_name"], as_index=False)
        .agg(
            revenue=("amount", "sum"),
            order_count=("order_id", "nunique"),
            quantity_sold=("quantity", "sum"),
        )
        .sort_values("order_month")
        .reset_index(drop=True)
    )
    monthly["revenue"] = monthly["revenue"].round(2)
    monthly["avg_order_value"] = (monthly["revenue"] / monthly["order_count"]).round(2)
    monthly["mom_growth_pct"] = (monthly["revenue"].pct_change() * 100.0).round(2)
    return monthly


def compute_quarterly_sales(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate quarterly revenue, orders, units sold, AOV, and QoQ growth %."""
    rec = get_recognized_orders(df)
    if rec.empty:
        return pd.DataFrame(
            columns=["year_quarter", "year", "quarter", "revenue", "order_count", "quantity_sold", "avg_order_value", "qoq_growth_pct"]
        )

    quarterly = (
        rec.groupby(["year_quarter", "year", "quarter"], as_index=False)
        .agg(
            revenue=("amount", "sum"),
            order_count=("order_id", "nunique"),
            quantity_sold=("quantity", "sum"),
        )
        .sort_values(["year", "quarter"])
        .reset_index(drop=True)
    )
    quarterly["revenue"] = quarterly["revenue"].round(2)
    quarterly["avg_order_value"] = (quarterly["revenue"] / quarterly["order_count"]).round(2)
    quarterly["qoq_growth_pct"] = (quarterly["revenue"].pct_change() * 100.0).round(2)
    return quarterly


def compute_yearly_sales(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate yearly revenue, order count, AOV, and YoY growth %."""
    rec = get_recognized_orders(df)
    if rec.empty:
        return pd.DataFrame(columns=["year", "revenue", "order_count", "quantity_sold", "avg_order_value", "yoy_growth_pct"])

    yearly = (
        rec.groupby("year", as_index=False)
        .agg(
            revenue=("amount", "sum"),
            order_count=("order_id", "nunique"),
            quantity_sold=("quantity", "sum"),
        )
        .sort_values("year")
        .reset_index(drop=True)
    )
    yearly["revenue"] = yearly["revenue"].round(2)
    yearly["avg_order_value"] = (yearly["revenue"] / yearly["order_count"]).round(2)
    yearly["yoy_growth_pct"] = (yearly["revenue"].pct_change() * 100.0).round(2)
    return yearly


def compute_weekday_sales(df: pd.DataFrame) -> pd.DataFrame:
    """Analyze sales volume and revenue by day of the week."""
    rec = get_recognized_orders(df)
    if rec.empty:
        return pd.DataFrame(columns=["weekday_name", "revenue", "order_count", "avg_order_value", "is_weekend"])

    weekday_df = (
        rec.groupby(["weekday", "weekday_name", "is_weekend"], as_index=False)
        .agg(
            revenue=("amount", "sum"),
            order_count=("order_id", "nunique"),
            quantity_sold=("quantity", "sum"),
        )
        .sort_values("weekday")
        .reset_index(drop=True)
    )
    weekday_df["revenue"] = weekday_df["revenue"].round(2)
    weekday_df["avg_order_value"] = (weekday_df["revenue"] / weekday_df["order_count"]).round(2)
    return weekday_df


def summarize_sales_extremes(monthly: pd.DataFrame, quarterly: pd.DataFrame) -> dict[str, Any]:
    """Identify best/lowest performing months and best performing quarter."""
    if monthly.empty or quarterly.empty:
        return {}

    best_m = monthly.loc[monthly["revenue"].idxmax()]
    low_m = monthly.loc[monthly["revenue"].idxmin()]
    best_q = quarterly.loc[quarterly["revenue"].idxmax()]
    low_q = quarterly.loc[quarterly["revenue"].idxmin()]

    valid_growth = monthly["mom_growth_pct"].dropna()
    return {
        "best_month": str(best_m["order_month"]),
        "best_month_revenue": float(best_m["revenue"]),
        "best_month_orders": int(best_m["order_count"]),
        "lowest_month": str(low_m["order_month"]),
        "lowest_month_revenue": float(low_m["revenue"]),
        "lowest_month_orders": int(low_m["order_count"]),
        "best_quarter": str(best_q["year_quarter"]),
        "best_quarter_revenue": float(best_q["revenue"]),
        "lowest_quarter": str(low_q["year_quarter"]),
        "lowest_quarter_revenue": float(low_q["revenue"]),
        "avg_mom_growth_pct": round(float(valid_growth.mean()), 2) if not valid_growth.empty else 0.0,
        "max_mom_growth_month": str(monthly.loc[valid_growth.idxmax(), "order_month"]) if not valid_growth.empty else None,
        "max_mom_growth_pct": float(valid_growth.max()) if not valid_growth.empty else 0.0,
    }


def compute_category_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Compute revenue, order count, AOV, quantity sold, and revenue share by category."""
    rec = get_recognized_orders(df)
    if rec.empty:
        return pd.DataFrame(
            columns=["category", "revenue", "order_count", "quantity_sold", "avg_order_value", "revenue_share_pct"]
        )

    cat = (
        rec.groupby("category", as_index=False)
        .agg(
            revenue=("amount", "sum"),
            order_count=("order_id", "nunique"),
            quantity_sold=("quantity", "sum"),
            avg_discount_pct=("discount", lambda s: round(float(s.mean()) * 100.0, 2)),
        )
        .sort_values("revenue", ascending=False)
        .reset_index(drop=True)
    )
    cat["revenue"] = cat["revenue"].round(2)
    cat["avg_order_value"] = (cat["revenue"] / cat["order_count"]).round(2)
    total_rev = cat["revenue"].sum()
    cat["revenue_share_pct"] = ((cat["revenue"] / total_rev) * 100.0).round(2) if total_rev > 0 else 0.0
    return cat


def compute_product_performance(df: pd.DataFrame, top_n: int = 10) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return Top N and Bottom N products ranked by recognized revenue."""
    rec = get_recognized_orders(df)
    if rec.empty:
        empty = pd.DataFrame(columns=["product_id", "product_name", "category", "revenue", "order_count", "quantity_sold", "avg_unit_price"])
        return empty, empty

    prod = (
        rec.groupby(["product_id", "product_name", "category"], as_index=False)
        .agg(
            revenue=("amount", "sum"),
            order_count=("order_id", "nunique"),
            quantity_sold=("quantity", "sum"),
            avg_unit_price=("unit_price", "mean"),
        )
        .sort_values("revenue", ascending=False)
        .reset_index(drop=True)
    )
    prod["revenue"] = prod["revenue"].round(2)
    prod["avg_unit_price"] = prod["avg_unit_price"].round(2)

    top_products = prod.head(top_n).reset_index(drop=True)
    bottom_products = prod.tail(top_n).sort_values("revenue", ascending=True).reset_index(drop=True)
    return top_products, bottom_products


def compute_month_category_pivot(df: pd.DataFrame) -> pd.DataFrame:
    """Create a month-by-category recognized revenue pivot table."""
    rec = get_recognized_orders(df)
    if rec.empty:
        return pd.DataFrame()

    pivot = pd.pivot_table(
        rec,
        values="amount",
        index="order_month",
        columns="category",
        aggfunc="sum",
        fill_value=0.0,
    ).round(2)
    return pivot.sort_index()
