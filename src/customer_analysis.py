"""Customer RFM segmentation, churn risk profiling, and Pareto analysis."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from src.feature_engineering import get_recognized_orders

SEGMENT_ORDER = [
    "VIP Customers",
    "Loyal Customers",
    "Regular Customers",
    "Potential Customers",
    "At-Risk Customers",
]


def _score_series(series: pd.Series, higher_is_better: bool = True) -> pd.Series:
    """Convert a numeric series into 1..5 quantile scores robustly."""
    if len(series) == 0:
        return pd.Series(dtype=int)
    if series.nunique() <= 1:
        return pd.Series(3, index=series.index, dtype=int)

    ranked = series.rank(method="first", ascending=higher_is_better)
    # 5 buckets; rank(method="first") guarantees unique values so qcut never drops edges
    scores = pd.qcut(ranked, q=min(5, len(series)), labels=False) + 1
    return scores.astype(int)


def _assign_rfm_segment(row: pd.Series) -> str:
    """Explainable RFM rule mapping R, F, M scores (1-5) to 5 business segments."""
    r = int(row["r_score"])
    f = int(row["f_score"])
    m = int(row["m_score"])

    if r >= 4 and f >= 4 and m >= 4:
        return "VIP Customers"
    if (r >= 3 and f >= 3 and m >= 3) or (f >= 4 and r >= 3):
        return "Loyal Customers"
    if r <= 2 and (f >= 2 or m >= 2):
        return "At-Risk Customers"
    if r >= 4 and f <= 2:
        return "Potential Customers"
    if r <= 2 and f == 1 and m <= 2:
        return "At-Risk Customers"
    return "Regular Customers"


def compute_customer_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate customer-level spending, frequency, recency, and RFM segments."""
    rec = get_recognized_orders(df)
    if rec.empty:
        return pd.DataFrame(
            columns=[
                "customer_id",
                "customer_name",
                "city",
                "state",
                "account_segment",
                "total_spending",
                "total_orders",
                "total_quantity",
                "avg_order_value",
                "first_purchase_date",
                "last_purchase_date",
                "recency_days",
                "active_span_days",
                "purchase_frequency_per_month",
                "r_score",
                "f_score",
                "m_score",
                "rfm_score",
                "rfm_segment",
            ]
        )

    snapshot_date = rec["order_date"].max() + pd.Timedelta(days=1)

    cust = (
        rec.groupby("customer_id", as_index=False)
        .agg(
            customer_name=("customer_name", "first"),
            city=("city", "first"),
            state=("state", "first"),
            account_segment=("customer_segment", "first"),
            total_spending=("amount", "sum"),
            total_orders=("order_id", "nunique"),
            total_quantity=("quantity", "sum"),
            first_purchase_date=("order_date", "min"),
            last_purchase_date=("order_date", "max"),
        )
    )
    cust["total_spending"] = cust["total_spending"].round(2)
    cust["avg_order_value"] = (cust["total_spending"] / cust["total_orders"]).round(2)
    cust["recency_days"] = (snapshot_date - cust["last_purchase_date"]).dt.days.astype(int)
    cust["active_span_days"] = ((cust["last_purchase_date"] - cust["first_purchase_date"]).dt.days + 1).astype(int)

    # Monthly purchase rate across observed dataset horizon (min 1 month)
    horizon_months = max(
        1.0,
        ((rec["order_date"].max() - rec["order_date"].min()).days + 1) / 30.4375,
    )
    cust["purchase_frequency_per_month"] = (cust["total_orders"] / horizon_months).round(3)

    # RFM scoring (R: lower recency_days is better; F & M: higher is better)
    cust["r_score"] = _score_series(cust["recency_days"], higher_is_better=False)
    cust["f_score"] = _score_series(cust["total_orders"], higher_is_better=True)
    cust["m_score"] = _score_series(cust["total_spending"], higher_is_better=True)
    cust["rfm_score"] = cust["r_score"] + cust["f_score"] + cust["m_score"]
    cust["rfm_segment"] = cust.apply(_assign_rfm_segment, axis=1)

    return cust.sort_values("total_spending", ascending=False).reset_index(drop=True)


def summarize_customer_segments(customer_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize customer count, revenue, share, and averages per RFM segment."""
    if customer_df.empty:
        return pd.DataFrame(
            columns=[
                "rfm_segment",
                "customer_count",
                "customer_share_pct",
                "total_revenue",
                "revenue_share_pct",
                "avg_spending",
                "avg_orders",
                "avg_recency_days",
            ]
        )

    seg = (
        customer_df.groupby("rfm_segment", as_index=False)
        .agg(
            customer_count=("customer_id", "count"),
            total_revenue=("total_spending", "sum"),
            avg_spending=("total_spending", "mean"),
            avg_orders=("total_orders", "mean"),
            avg_recency_days=("recency_days", "mean"),
        )
    )
    total_cust = seg["customer_count"].sum()
    total_rev = seg["total_revenue"].sum()
    seg["customer_share_pct"] = ((seg["customer_count"] / total_cust) * 100.0).round(2) if total_cust else 0.0
    seg["revenue_share_pct"] = ((seg["total_revenue"] / total_rev) * 100.0).round(2) if total_rev else 0.0
    seg["total_revenue"] = seg["total_revenue"].round(2)
    seg["avg_spending"] = seg["avg_spending"].round(2)
    seg["avg_orders"] = seg["avg_orders"].round(2)
    seg["avg_recency_days"] = seg["avg_recency_days"].round(1)

    order_map = {name: i for i, name in enumerate(SEGMENT_ORDER)}
    seg["_sort"] = seg["rfm_segment"].map(lambda x: order_map.get(x, 99))
    return seg.sort_values("_sort").drop(columns="_sort").reset_index(drop=True)


def run_rfm_kmeans_validation(customer_df: pd.DataFrame, n_clusters: int = 5, random_state: int = 42) -> pd.DataFrame:
    """Optional Scikit-learn K-Means clustering on standardized RFM features for comparison."""
    if len(customer_df) < n_clusters:
        out = customer_df.copy()
        out["kmeans_cluster"] = 0
        return out

    features = customer_df[["recency_days", "total_orders", "total_spending"]].copy()
    features["total_spending"] = np.log1p(features["total_spending"])
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)

    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    out = customer_df.copy()
    out["kmeans_cluster"] = km.fit_predict(scaled)
    return out


def compute_pareto_analysis(customer_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Rank customers by spending, compute cumulative revenue %, and evaluate the 80/20 rule."""
    if customer_df.empty:
        return pd.DataFrame(), {}

    pareto = customer_df[
        [
            "customer_id",
            "customer_name",
            "rfm_segment",
            "total_spending",
            "total_orders",
            "avg_order_value",
            "recency_days",
        ]
    ].sort_values("total_spending", ascending=False).reset_index(drop=True)

    n_customers = len(pareto)
    total_revenue = float(pareto["total_spending"].sum())

    pareto["rank"] = np.arange(1, n_customers + 1)
    pareto["customer_pct"] = ((pareto["rank"] / n_customers) * 100.0).round(2)
    pareto["revenue_pct"] = ((pareto["total_spending"] / total_revenue) * 100.0).round(4) if total_revenue > 0 else 0.0
    pareto["cumulative_revenue"] = pareto["total_spending"].cumsum().round(2)
    pareto["cumulative_revenue_pct"] = (
        ((pareto["cumulative_revenue"] / total_revenue) * 100.0).round(2) if total_revenue > 0 else 0.0
    )

    top_10_n = max(1, int(np.ceil(n_customers * 0.10)))
    top_20_n = max(1, int(np.ceil(n_customers * 0.20)))

    pareto["is_top_10_pct"] = pareto["rank"] <= top_10_n
    pareto["is_top_20_pct"] = pareto["rank"] <= top_20_n

    top_10_rev = round(float(pareto.loc[pareto["is_top_10_pct"], "total_spending"].sum()), 2)
    top_20_rev = round(float(pareto.loc[pareto["is_top_20_pct"], "total_spending"].sum()), 2)
    top_10_share = round((top_10_rev / total_revenue) * 100.0, 2) if total_revenue > 0 else 0.0
    top_20_share = round((top_20_rev / total_revenue) * 100.0, 2) if total_revenue > 0 else 0.0

    # Find exact % of customers needed to reach 80% of revenue
    reached_80 = pareto.loc[pareto["cumulative_revenue_pct"] >= 80.0]
    pct_customers_for_80_rev = float(reached_80.iloc[0]["customer_pct"]) if not reached_80.empty else 100.0
    n_customers_for_80_rev = int(reached_80.iloc[0]["rank"]) if not reached_80.empty else n_customers

    # Strict evaluation: does top 20% generate >= 75-80%?
    strict_80_20_applies = top_20_share >= 80.0
    near_pareto = 70.0 <= top_20_share < 80.0
    if strict_80_20_applies:
        pareto_verdict = (
            f"Yes — the 80/20 principle strictly holds: the top 20% of customers ({top_20_n} customers) "
            f"generate {top_20_share:.2f}% of total recognized revenue."
        )
    elif near_pareto:
        pareto_verdict = (
            f"Partially / Moderately — revenue is concentrated, though slightly flatter than strict 80/20: "
            f"the top 20% ({top_20_n} customers) drive {top_20_share:.2f}% of revenue, while 80% of revenue "
            f"comes from the top {pct_customers_for_80_rev:.1f}% ({n_customers_for_80_rev} customers)."
        )
    else:
        pareto_verdict = (
            f"No — the strict 80/20 principle does not apply to this dataset. Revenue is more evenly distributed: "
            f"the top 20% ({top_20_n} customers) contribute {top_20_share:.2f}% of revenue, and reaching 80% of "
            f"total revenue requires the top {pct_customers_for_80_rev:.1f}% ({n_customers_for_80_rev} customers)."
        )

    summary = {
        "total_customers": n_customers,
        "total_revenue": round(total_revenue, 2),
        "top_10_pct_count": top_10_n,
        "top_10_pct_revenue": top_10_rev,
        "top_10_pct_share": top_10_share,
        "top_20_pct_count": top_20_n,
        "top_20_pct_revenue": top_20_rev,
        "top_20_pct_share": top_20_share,
        "customers_for_80_pct_revenue": n_customers_for_80_rev,
        "pct_customers_for_80_pct_revenue": pct_customers_for_80_rev,
        "strict_80_20_applies": strict_80_20_applies,
        "pareto_verdict": pareto_verdict,
    }
    return pareto, summary
