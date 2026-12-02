"""Streamlit Business Intelligence Dashboard.

Customer Churn / Sales Trend Analysis - E-Commerce Business Intelligence System.
"""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.customer_analysis import (
    compute_customer_metrics,
    compute_pareto_analysis,
    summarize_customer_segments,
)
from src.data_cleaning import clean_sales_data, load_sales_data, validate_sales_data
from src.data_generator import save_synthetic_dataset
from src.feature_engineering import (
    apply_dashboard_filters,
    compute_core_kpis,
    engineer_features,
)
from src.report_generator import build_recommendations
from src.sales_analysis import (
    compute_category_analysis,
    compute_month_category_pivot,
    compute_monthly_sales,
    compute_product_performance,
    compute_quarterly_sales,
    compute_weekday_sales,
    summarize_sales_extremes,
)
from src.visualizations import (
    plotly_category_heatmap,
    plotly_category_revenue,
    plotly_customer_segments,
    plotly_mom_growth,
    plotly_monthly_revenue,
    plotly_pareto,
    plotly_quarterly_revenue,
    plotly_spending_distribution,
    plotly_top_products,
)

st.set_page_config(
    page_title="E-Commerce BI | Sales & Churn Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background: linear-gradient(160deg, #070D1F 0%, #0A1128 55%, #0E1A3B 100%);
        color: #E2E8F0;
    }
    section[data-testid="stSidebar"] {
        background-color: #09122B;
        border-right: 1px solid rgba(56, 189, 248, 0.18);
    }
    .kpi-card {
        background: linear-gradient(145deg, #111C3A 0%, #16244A 100%);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 12px;
        padding: 16px 18px;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.28);
    }
    .kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        margin-bottom: 6px;
        font-weight: 600;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #38BDF8;
        line-height: 1.15;
    }
    .kpi-sub {
        font-size: 0.76rem;
        color: #CBD5E1;
        margin-top: 5px;
    }
    .insight-card {
        background: rgba(17, 28, 58, 0.85);
        border-left: 4px solid #38BDF8;
        border-radius: 8px;
        padding: 14px 16px;
        margin-bottom: 12px;
    }
    .rec-card {
        background: rgba(17, 28, 58, 0.9);
        border: 1px solid rgba(56, 189, 248, 0.22);
        border-radius: 10px;
        padding: 16px;
        margin-bottom: 12px;
    }
    .badge-synthetic {
        display: inline-block;
        background: rgba(245, 158, 11, 0.15);
        border: 1px solid rgba(245, 158, 11, 0.45);
        color: #FBBF24;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def _load_default_dataset() -> tuple[pd.DataFrame, dict]:
    data_path = PROJECT_ROOT / "data" / "ecommerce_sales.csv"
    if not data_path.exists():
        save_synthetic_dataset(data_path)
    raw = load_sales_data(data_path)
    val = validate_sales_data(raw)
    cleaned, summary = clean_sales_data(raw)
    return engineer_features(cleaned), {"validation": val.to_dict(), "cleaning": summary.to_dict()}


def _load_uploaded_dataset(uploaded_file) -> tuple[pd.DataFrame, dict]:
    raw = load_sales_data(uploaded_file)
    val = validate_sales_data(raw)
    cleaned, summary = clean_sales_data(raw)
    return engineer_features(cleaned), {"validation": val.to_dict(), "cleaning": summary.to_dict()}


def _render_kpi_card(label: str, value: str, sub: str = "") -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    # Sidebar: Data source & navigation
    st.sidebar.title("📊 E-Commerce BI")
    st.sidebar.caption("Sales Trend & Customer Churn Analytics")

    uploaded_csv = st.sidebar.file_uploader("Upload External CSV (Optional)", type=["csv"])
    if uploaded_csv is not None:
        try:
            base_df, meta = _load_uploaded_dataset(uploaded_csv)
            is_synthetic = False
            st.sidebar.success(f"Loaded {len(base_df):,} cleaned records from uploaded CSV.")
        except Exception as exc:
            st.sidebar.error(f"Failed to load uploaded CSV: {exc}")
            base_df, meta = _load_default_dataset()
            is_synthetic = True
    else:
        base_df, meta = _load_default_dataset()
        is_synthetic = True

    section = st.sidebar.radio(
        "Navigation",
        [
            "Executive Overview",
            "Sales Trends",
            "Product Analytics",
            "Customer Analytics",
            "Business Insights",
        ],
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("Interactive Filters")

    min_dt = base_df["order_date"].min().date()
    max_dt = base_df["order_date"].max().date()
    date_sel = st.sidebar.date_input("Date Range", value=(min_dt, max_dt), min_value=min_dt, max_value=max_dt)
    if isinstance(date_sel, (tuple, list)) and len(date_sel) == 2:
        start_dt, end_dt = date_sel[0], date_sel[1]
    else:
        start_dt, end_dt = min_dt, max_dt

    all_categories = sorted(base_df["category"].dropna().unique().tolist())
    sel_categories = st.sidebar.multiselect("Category", all_categories, default=all_categories)

    all_cities = sorted(base_df["city"].dropna().unique().tolist())
    sel_cities = st.sidebar.multiselect("City", all_cities, default=all_cities)

    all_segments = sorted(base_df["customer_segment"].dropna().unique().tolist())
    sel_segments = st.sidebar.multiselect("Account Segment", all_segments, default=all_segments)

    all_statuses = sorted(base_df["order_status"].dropna().unique().tolist())
    sel_statuses = st.sidebar.multiselect("Order Status", all_statuses, default=all_statuses)

    filtered_df = apply_dashboard_filters(
        base_df,
        start_date=start_dt,
        end_date=end_dt,
        categories=sel_categories,
        cities=sel_cities,
        customer_segments=sel_segments,
        order_statuses=sel_statuses,
    )

    # Header
    badge_html = (
        '<span class="badge-synthetic">SYNTHETIC DATASET — FOR ANALYTICAL DEMONSTRATION ONLY</span>'
        if is_synthetic
        else '<span class="badge-synthetic">EXTERNAL UPLOADED DATASET</span>'
    )
    st.markdown(
        f"""
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; margin-bottom:10px;">
            <div>
                <h2 style="margin:0; color:#F8FAFC;">Customer Churn &amp; E-Commerce Sales Intelligence</h2>
                <p style="margin:2px 0 0 0; color:#94A3B8; font-size:0.9rem;">
                    Filtered Window: {start_dt} to {end_dt} &nbsp;|&nbsp; Matching Orders: {len(filtered_df):,}
                </p>
            </div>
            <div>{badge_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if filtered_df.empty:
        st.warning("No order records match the current filter selection. Broaden one or more sidebar filters.")
        return

    kpis = compute_core_kpis(filtered_df)
    if kpis["total_orders"] == 0:
        st.warning(
            "Current filter selection contains only Cancelled/Returned orders ($0 recognized revenue). "
            "Include Completed or Shipped statuses to view recognized sales analytics."
        )
        return

    monthly = compute_monthly_sales(filtered_df)
    quarterly = compute_quarterly_sales(filtered_df)
    weekday_df = compute_weekday_sales(filtered_df)
    extremes = summarize_sales_extremes(monthly, quarterly)
    category_df = compute_category_analysis(filtered_df)
    top_products, bottom_products = compute_product_performance(filtered_df, top_n=10)
    month_cat_pivot = compute_month_category_pivot(filtered_df)

    customer_df = compute_customer_metrics(filtered_df)
    seg_summary = summarize_customer_segments(customer_df)
    pareto_df, pareto_summary = compute_pareto_analysis(customer_df)
    recommendations = build_recommendations(kpis, extremes, category_df, seg_summary, pareto_summary)

    # ------------------------------------------------------------------
    # Section A: Executive Overview
    # ------------------------------------------------------------------
    if section == "Executive Overview":
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            _render_kpi_card("Total Revenue", f"${kpis['total_revenue']:,.2f}", "Recognized sales")
        with c2:
            _render_kpi_card("Total Orders", f"{kpis['total_orders']:,}", f"of {kpis['total_all_orders']:,} total orders")
        with c3:
            _render_kpi_card("Total Customers", f"{kpis['total_customers']:,}", f"Rev/Cust: ${kpis['revenue_per_customer']:,.2f}")
        with c4:
            _render_kpi_card("Avg Order Value", f"${kpis['average_order_value']:,.2f}", f"Cancel rate: {kpis['cancellation_rate_pct']:.1f}%")
        with c5:
            _render_kpi_card("Products Sold", f"{kpis['total_quantity_sold']:,}", f"Return rate: {kpis['return_rate_pct']:.1f}%")

        st.markdown("<br>", unsafe_allow_html=True)
        col_left, col_right = st.columns([1.45, 1])
        with col_left:
            st.plotly_chart(plotly_monthly_revenue(monthly), use_container_width=True)
        with col_right:
            st.plotly_chart(plotly_category_revenue(category_df), use_container_width=True)

        col_b1, col_b2 = st.columns(2)
        with col_b1:
            st.plotly_chart(plotly_customer_segments(seg_summary), use_container_width=True)
        with col_b2:
            st.plotly_chart(plotly_pareto(pareto_df, pareto_summary), use_container_width=True)

    # ------------------------------------------------------------------
    # Section B: Sales Trends
    # ------------------------------------------------------------------
    elif section == "Sales Trends":
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            _render_kpi_card("Peak Month", extremes.get("best_month", "N/A"), f"${extremes.get('best_month_revenue', 0):,.2f}")
        with c2:
            _render_kpi_card("Lowest Month", extremes.get("lowest_month", "N/A"), f"${extremes.get('lowest_month_revenue', 0):,.2f}")
        with c3:
            _render_kpi_card("Best Quarter", extremes.get("best_quarter", "N/A"), f"${extremes.get('best_quarter_revenue', 0):,.2f}")
        with c4:
            _render_kpi_card("Avg MoM Growth", f"{extremes.get('avg_mom_growth_pct', 0):+.2f}%", f"Max: {extremes.get('max_mom_growth_pct', 0):+.1f}%")

        st.markdown("<br>", unsafe_allow_html=True)
        st.plotly_chart(plotly_monthly_revenue(monthly), use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(plotly_mom_growth(monthly), use_container_width=True)
        with col2:
            st.plotly_chart(plotly_quarterly_revenue(quarterly), use_container_width=True)

        st.subheader("Weekday vs. Weekend Performance")
        st.dataframe(weekday_df, use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # Section C: Product Analytics
    # ------------------------------------------------------------------
    elif section == "Product Analytics":
        st.subheader("Category Performance Summary")
        col1, col2 = st.columns([1.15, 1])
        with col1:
            st.plotly_chart(plotly_category_revenue(category_df), use_container_width=True)
        with col2:
            st.dataframe(category_df, use_container_width=True, hide_index=True)

        col_t, col_b = st.columns(2)
        with col_t:
            st.plotly_chart(plotly_top_products(top_products), use_container_width=True)
        with col_b:
            st.subheader("Bottom 10 Products by Revenue")
            st.dataframe(bottom_products, use_container_width=True, hide_index=True)

        if not month_cat_pivot.empty:
            st.plotly_chart(plotly_category_heatmap(month_cat_pivot), use_container_width=True)

    # ------------------------------------------------------------------
    # Section D: Customer Analytics
    # ------------------------------------------------------------------
    elif section == "Customer Analytics":
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            _render_kpi_card("Top 10% Customers", f"{pareto_summary.get('top_10_pct_count', 0)}", f"Drive {pareto_summary.get('top_10_pct_share', 0):.1f}% rev")
        with c2:
            _render_kpi_card("Top 20% Customers", f"{pareto_summary.get('top_20_pct_count', 0)}", f"Drive {pareto_summary.get('top_20_pct_share', 0):.1f}% rev")
        with c3:
            _render_kpi_card("80% Rev Threshold", f"{pareto_summary.get('pct_customers_for_80_pct_revenue', 0):.1f}%", f"{pareto_summary.get('customers_for_80_pct_revenue', 0)} customers")
        with c4:
            at_risk = seg_summary.loc[seg_summary["rfm_segment"] == "At-Risk Customers", "customer_count"]
            at_risk_cnt = int(at_risk.iloc[0]) if not at_risk.empty else 0
            _render_kpi_card("At-Risk Customers", f"{at_risk_cnt}", "Churn intervention target")

        st.markdown("<br>", unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(plotly_customer_segments(seg_summary), use_container_width=True)
        with col2:
            st.plotly_chart(plotly_pareto(pareto_df, pareto_summary), use_container_width=True)

        st.info(f"**Pareto 80/20 Assessment:** {pareto_summary.get('pareto_verdict', '')}")

        col_s1, col_s2 = st.columns([1.1, 1])
        with col_s1:
            st.plotly_chart(plotly_spending_distribution(customer_df), use_container_width=True)
        with col_s2:
            st.subheader("Top 15 Customers by Spending")
            st.dataframe(
                customer_df[
                    ["customer_id", "customer_name", "rfm_segment", "total_spending", "total_orders", "avg_order_value", "recency_days"]
                ].head(15),
                use_container_width=True,
                hide_index=True,
            )

    # ------------------------------------------------------------------
    # Section E: Business Insights
    # ------------------------------------------------------------------
    elif section == "Business Insights":
        top_cat = category_df.iloc[0]
        vip_row = seg_summary.loc[seg_summary["rfm_segment"] == "VIP Customers"]
        top_seg = seg_summary.sort_values("total_revenue", ascending=False).iloc[0]

        st.subheader("Key Executive Insights")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(
                f"""
                <div class="insight-card">
                    <b>Best-Performing Category:</b> {top_cat['category']}<br>
                    Generated <b>${top_cat['revenue']:,.2f}</b> ({top_cat['revenue_share_pct']:.1f}% of revenue) across {int(top_cat['order_count']):,} orders with an AOV of <b>${top_cat['avg_order_value']:,.2f}</b>.
                </div>
                <div class="insight-card">
                    <b>Highest Revenue Month:</b> {extremes.get('best_month', 'N/A')}<br>
                    Delivered <b>${extremes.get('best_month_revenue', 0):,.2f}</b> ({extremes.get('best_month_orders', 0)} orders), vs. lowest month {extremes.get('lowest_month', 'N/A')} at <b>${extremes.get('lowest_month_revenue', 0):,.2f}</b>.
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col2:
            st.markdown(
                f"""
                <div class="insight-card">
                    <b>Most Valuable Customer Segment:</b> {top_seg['rfm_segment']}<br>
                    Contributed <b>${top_seg['total_revenue']:,.2f}</b> ({top_seg['revenue_share_pct']:.1f}% of total revenue) from {int(top_seg['customer_count'])} customers (avg spend ${top_seg['avg_spending']:,.2f}).
                </div>
                <div class="insight-card">
                    <b>Revenue Concentration &amp; Risks:</b><br>
                    Top 10% of buyers generate <b>{pareto_summary.get('top_10_pct_share', 0):.1f}%</b> of revenue; {kpis['cancelled_orders']} cancelled ({kpis['cancellation_rate_pct']:.1f}%) and {kpis['returned_orders']} returned ({kpis['return_rate_pct']:.1f}%) orders highlight fulfillment/return leakage.
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.subheader("Actionable Business Recommendations")
        for rec in recommendations:
            st.markdown(
                f"""
                <div class="rec-card">
                    <h4 style="margin:0 0 8px 0; color:#38BDF8;">{rec['title']}</h4>
                    <p style="margin:4px 0;"><b>Observed Finding:</b> {rec['finding']}</p>
                    <p style="margin:4px 0;"><b>Supporting Evidence:</b> {rec['evidence']}</p>
                    <p style="margin:4px 0;"><b>Suggested Action:</b> {rec['action']}</p>
                    <p style="margin:4px 0 0 0;"><b>Expected Benefit:</b> {rec['benefit']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with st.expander("Data Quality & Cleaning Audit Summary"):
            st.json(meta)


if __name__ == "__main__":
    main()
