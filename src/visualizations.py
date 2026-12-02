"""Matplotlib, Seaborn, and Plotly visualizations for sales & customer analytics."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns

# Palette aligned with dark navy & blue BI aesthetic (plus crisp print charts)
NAVY_BG = "#0A1128"
CARD_BG = "#111C3A"
ACCENT_BLUE = "#38BDF8"
PRIMARY_BLUE = "#2563EB"
TEAL = "#14B8A6"
AMBER = "#F59E0B"
CORAL = "#EF4444"
SLATE_TEXT = "#1E293B"
LIGHT_TEXT = "#E2E8F0"
GRID_LIGHT = "#E2E8F0"

SEGMENT_COLORS = {
    "VIP Customers": "#2563EB",
    "Loyal Customers": "#0EA5E9",
    "Regular Customers": "#14B8A6",
    "Potential Customers": "#F59E0B",
    "At-Risk Customers": "#EF4444",
}


def _apply_print_style() -> None:
    """Set clean light-background publication styling for Matplotlib/Seaborn charts."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CBD5E1",
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
        }
    )


def _save_if_requested(fig: plt.Figure, save_path: Optional[str | Path]) -> None:
    if save_path is not None:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=180, bbox_inches="tight", facecolor="white")


# ---------------------------------------------------------------------------
# Matplotlib / Seaborn Charts (for Notebook, ReportLab PDF, and README)
# ---------------------------------------------------------------------------


def plot_monthly_revenue_trend(
    monthly: pd.DataFrame, save_path: Optional[str | Path] = None
) -> plt.Figure:
    """Line chart of monthly recognized revenue highlighting peak and trough months."""
    _apply_print_style()
    fig, ax = plt.subplots(figsize=(11, 4.6))

    x = np.arange(len(monthly))
    y = monthly["revenue"].to_numpy()
    labels = monthly["order_month"].tolist()

    ax.plot(x, y, color=PRIMARY_BLUE, linewidth=2.5, marker="o", markersize=5.5, label="Monthly Revenue")
    ax.fill_between(x, y, color=ACCENT_BLUE, alpha=0.14)

    if len(monthly) > 0:
        max_idx = int(np.argmax(y))
        min_idx = int(np.argmin(y))

        ax.scatter([max_idx], [y[max_idx]], color=TEAL, s=110, zorder=5, label=f"Peak ({labels[max_idx]})")
        ax.annotate(
            f"Peak: ${y[max_idx]:,.0f}",
            xy=(max_idx, y[max_idx]),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            fontweight="bold",
            color="#0F766E",
            bbox=dict(boxstyle="round,pad=0.25", fc="#CCFBF1", ec="#14B8A6", lw=0.8),
        )

        ax.scatter([min_idx], [y[min_idx]], color=CORAL, s=110, zorder=5, label=f"Lowest ({labels[min_idx]})")
        ax.annotate(
            f"Low: ${y[min_idx]:,.0f}",
            xy=(min_idx, y[min_idx]),
            xytext=(0, -22),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            fontweight="bold",
            color="#B91C1C",
            bbox=dict(boxstyle="round,pad=0.25", fc="#FEE2E2", ec="#EF4444", lw=0.8),
        )

    ax.set_title("Monthly Recognized Revenue Trend (Peak & Trough Highlighted)")
    ax.set_xlabel("Order Month")
    ax.set_ylabel("Revenue (USD)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax.set_ylim(0, max(y) * 1.18 if len(y) else 1)
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig


def plot_monthly_order_volume(
    monthly: pd.DataFrame, save_path: Optional[str | Path] = None
) -> plt.Figure:
    """Bar chart of monthly recognized order volume with AOV overlay."""
    _apply_print_style()
    fig, ax1 = plt.subplots(figsize=(11, 4.5))

    x = np.arange(len(monthly))
    labels = monthly["order_month"].tolist()
    bars = ax1.bar(x, monthly["order_count"], color="#3B82F6", alpha=0.85, label="Orders")
    ax1.set_title("Monthly Order Volume & Average Order Value")
    ax1.set_xlabel("Order Month")
    ax1.set_ylabel("Order Count", color="#1D4ED8")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=45, ha="right")

    ax2 = ax1.twinx()
    ax2.plot(x, monthly["avg_order_value"], color=AMBER, marker="s", linewidth=2, markersize=4.5, label="AOV ($)")
    ax2.set_ylabel("Average Order Value (USD)", color="#B45309")
    ax2.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax2.grid(False)

    for bar in bars:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{int(h)}", ha="center", va="bottom", fontsize=7.5)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True)
    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig


def plot_quarterly_revenue(
    quarterly: pd.DataFrame, save_path: Optional[str | Path] = None
) -> plt.Figure:
    """Bar chart comparing quarterly revenue."""
    _apply_print_style()
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    colors = [TEAL if r == quarterly["revenue"].max() else "#3B82F6" for r in quarterly["revenue"]]
    bars = ax.bar(quarterly["year_quarter"], quarterly["revenue"], color=colors, width=0.58)

    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h, f"${h:,.0f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_title("Quarterly Recognized Revenue Comparison")
    ax.set_xlabel("Quarter")
    ax.set_ylabel("Revenue (USD)")
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax.set_ylim(0, quarterly["revenue"].max() * 1.15 if len(quarterly) else 1)
    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig


def plot_weekday_sales(
    weekday_df: pd.DataFrame, save_path: Optional[str | Path] = None
) -> plt.Figure:
    """Dual-panel chart of weekday revenue and order count."""
    _apply_print_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    palette = [AMBER if wknd else PRIMARY_BLUE for wknd in weekday_df["is_weekend"]]
    axes[0].bar(weekday_df["weekday_name"], weekday_df["revenue"], color=palette)
    axes[0].set_title("Revenue by Day of Week (Weekend Highlighted)")
    axes[0].set_ylabel("Revenue (USD)")
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))

    axes[1].bar(weekday_df["weekday_name"], weekday_df["order_count"], color=palette)
    axes[1].set_title("Order Volume by Day of Week")
    axes[1].set_ylabel("Orders")
    axes[1].tick_params(axis="x", rotation=30)

    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig


def plot_mom_revenue_growth(
    monthly: pd.DataFrame, save_path: Optional[str | Path] = None
) -> plt.Figure:
    """Bar chart of Month-over-Month revenue growth percentage."""
    _apply_print_style()
    growth_df = monthly.dropna(subset=["mom_growth_pct"]).copy()
    fig, ax = plt.subplots(figsize=(11, 4.2))
    colors = [TEAL if v >= 0 else CORAL for v in growth_df["mom_growth_pct"]]
    bars = ax.bar(growth_df["order_month"], growth_df["mom_growth_pct"], color=colors)
    ax.axhline(0, color="#475569", linewidth=1.0)
    ax.set_title("Month-over-Month (MoM) Revenue Growth (%)")
    ax.set_xlabel("Order Month")
    ax.set_ylabel("Growth (%)")
    ax.tick_params(axis="x", rotation=45)

    for bar in bars:
        h = bar.get_height()
        offset = 1.5 if h >= 0 else -4.0
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + offset,
            f"{h:+.1f}%",
            ha="center",
            va="bottom" if h >= 0 else "top",
            fontsize=7,
        )

    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig


def plot_category_analysis(
    cat_df: pd.DataFrame, save_path: Optional[str | Path] = None
) -> plt.Figure:
    """Two-panel category revenue & AOV comparison chart."""
    _apply_print_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

    ordered = cat_df.sort_values("revenue", ascending=True)
    bars = axes[0].barh(ordered["category"], ordered["revenue"], color=PRIMARY_BLUE)
    axes[0].set_title("Recognized Revenue by Category")
    axes[0].set_xlabel("Revenue (USD)")
    axes[0].xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    for bar, share in zip(bars, ordered["revenue_share_pct"]):
        w = bar.get_width()
        axes[0].text(w + ordered["revenue"].max() * 0.01, bar.get_y() + bar.get_height() / 2, f"${w:,.0f} ({share:.1f}%)", va="center", fontsize=8.5)
    axes[0].set_xlim(0, ordered["revenue"].max() * 1.28 if len(ordered) else 1)

    axes[1].bar(cat_df["category"], cat_df["avg_order_value"], color=ACCENT_BLUE, label="Avg Order Value ($)")
    axes[1].set_title("Average Order Value & Order Count by Category")
    axes[1].set_ylabel("Average Order Value (USD)", color="#0284C7")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))

    ax2 = axes[1].twinx()
    ax2.plot(cat_df["category"], cat_df["order_count"], color=AMBER, marker="o", linewidth=2.2, label="Orders")
    ax2.set_ylabel("Order Count", color="#B45309")
    ax2.grid(False)

    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig


def plot_top_bottom_products(
    top_df: pd.DataFrame, bottom_df: pd.DataFrame, save_path: Optional[str | Path] = None
) -> plt.Figure:
    """Side-by-side horizontal bar chart of Top 10 and Bottom 10 products by revenue."""
    _apply_print_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))

    t_plot = top_df.sort_values("revenue", ascending=True)
    axes[0].barh(t_plot["product_name"], t_plot["revenue"], color=TEAL)
    axes[0].set_title("Top 10 Products by Revenue")
    axes[0].set_xlabel("Revenue (USD)")
    axes[0].xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))

    b_plot = bottom_df.sort_values("revenue", ascending=False)
    axes[1].barh(b_plot["product_name"], b_plot["revenue"], color="#64748B")
    axes[1].set_title("Bottom 10 Products by Revenue")
    axes[1].set_xlabel("Revenue (USD)")
    axes[1].xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))

    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig


def plot_month_category_heatmap(
    pivot_df: pd.DataFrame, save_path: Optional[str | Path] = None
) -> plt.Figure:
    """Heatmap of monthly revenue across product categories."""
    _apply_print_style()
    fig, ax = plt.subplots(figsize=(11, 7.2))
    sns.heatmap(
        pivot_df,
        cmap="YlGnBu",
        annot=True,
        fmt=".0f",
        linewidths=0.4,
        cbar_kws={"label": "Revenue (USD)"},
        ax=ax,
    )
    ax.set_title("Monthly Revenue Heatmap by Product Category (USD)")
    ax.set_xlabel("Category")
    ax.set_ylabel("Order Month")
    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig


def plot_customer_segmentation(
    seg_summary: pd.DataFrame, save_path: Optional[str | Path] = None
) -> plt.Figure:
    """Grouped comparison of Customer Share % vs Revenue Share % across RFM segments."""
    _apply_print_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

    x = np.arange(len(seg_summary))
    width = 0.36
    axes[0].bar(x - width / 2, seg_summary["customer_share_pct"], width, label="Customer Share (%)", color="#60A5FA")
    axes[0].bar(x + width / 2, seg_summary["revenue_share_pct"], width, label="Revenue Share (%)", color=PRIMARY_BLUE)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(seg_summary["rfm_segment"], rotation=22, ha="right")
    axes[0].set_ylabel("Share (%)")
    axes[0].set_title("Customer Share vs. Revenue Contribution by Segment")
    axes[0].legend()

    colors = [SEGMENT_COLORS.get(s, PRIMARY_BLUE) for s in seg_summary["rfm_segment"]]
    bars = axes[1].bar(seg_summary["rfm_segment"], seg_summary["avg_spending"], color=colors)
    axes[1].set_title("Average Customer Lifetime Spend by RFM Segment")
    axes[1].set_ylabel("Average Spending (USD)")
    axes[1].tick_params(axis="x", rotation=22)
    axes[1].yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    for bar in bars:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h, f"${h:,.0f}", ha="center", va="bottom", fontsize=8.5)

    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig


def plot_pareto_chart(
    pareto_df: pd.DataFrame, pareto_summary: dict, save_path: Optional[str | Path] = None
) -> plt.Figure:
    """Pareto chart showing cumulative revenue % across ranked customers."""
    _apply_print_style()
    fig, ax1 = plt.subplots(figsize=(10.5, 4.6))

    x = pareto_df["customer_pct"].to_numpy()
    y_cum = pareto_df["cumulative_revenue_pct"].to_numpy()
    y_rev = pareto_df["total_spending"].to_numpy()

    ax1.bar(x, y_rev, width=100.0 / max(len(x), 1), color="#93C5FD", alpha=0.65, label="Customer Spend ($)")
    ax1.set_xlabel("Cumulative % of Customers (Ranked Highest to Lowest Spend)")
    ax1.set_ylabel("Customer Total Spending (USD)", color="#1D4ED8")
    ax1.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))

    ax2 = ax1.twinx()
    ax2.plot(x, y_cum, color=PRIMARY_BLUE, linewidth=2.6, label="Cumulative Revenue (%)")
    ax2.axhline(80.0, color=CORAL, linestyle="--", linewidth=1.4, label="80% Revenue Threshold")
    ax2.axvline(10.0, color=AMBER, linestyle=":", linewidth=1.6, label=f"Top 10% ({pareto_summary.get('top_10_pct_share', 0):.1f}% rev)")
    ax2.axvline(20.0, color=TEAL, linestyle=":", linewidth=1.6, label=f"Top 20% ({pareto_summary.get('top_20_pct_share', 0):.1f}% rev)")
    ax2.set_ylabel("Cumulative Revenue (%)", color=PRIMARY_BLUE)
    ax2.set_ylim(0, 105)
    ax2.grid(False)

    ax1.set_title("Customer Revenue Pareto Analysis (Cumulative Concentration)")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="center right", frameon=True, fontsize=8.5)

    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig


def plot_order_status_and_spend_dist(
    df: pd.DataFrame, customer_df: pd.DataFrame, save_path: Optional[str | Path] = None
) -> plt.Figure:
    """Two-panel EDA summary: Order Status Distribution & Customer Spending Distribution."""
    _apply_print_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    status_counts = df["order_status"].value_counts()
    status_colors = {
        "Completed": PRIMARY_BLUE,
        "Shipped": ACCENT_BLUE,
        "Cancelled": CORAL,
        "Returned": AMBER,
        "Pending": "#94A3B8",
    }
    colors = [status_colors.get(s, "#64748B") for s in status_counts.index]
    bars = axes[0].bar(status_counts.index, status_counts.values, color=colors)
    axes[0].set_title("Order Status Distribution (All Orders)")
    axes[0].set_ylabel("Number of Orders")
    for bar in bars:
        h = bar.get_height()
        pct = (h / len(df)) * 100.0 if len(df) else 0
        axes[0].text(bar.get_x() + bar.get_width() / 2, h, f"{int(h)}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=8.5)
    axes[0].set_ylim(0, status_counts.max() * 1.18 if len(status_counts) else 1)

    sns.histplot(customer_df["total_spending"], bins=28, kde=True, color=PRIMARY_BLUE, ax=axes[1])
    axes[1].set_title("Customer Total Spending Distribution (Right-Skewed)")
    axes[1].set_xlabel("Total Customer Spend (USD)")
    axes[1].set_ylabel("Number of Customers")
    axes[1].xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))

    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig


# ---------------------------------------------------------------------------
# Dark Navy Plotly Builders (for Streamlit BI Dashboard)
# ---------------------------------------------------------------------------


def _style_plotly(fig: go.Figure, title: str, height: int = 380) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=LIGHT_TEXT)),
        paper_bgcolor="rgba(17, 28, 58, 0.85)",
        plot_bgcolor="rgba(10, 17, 40, 0.65)",
        font=dict(color=LIGHT_TEXT, family="Inter, Segoe UI, sans-serif"),
        height=height,
        margin=dict(l=45, r=25, t=50, b=45),
        xaxis=dict(gridcolor="rgba(148, 163, 184, 0.14)", zerolinecolor="rgba(148, 163, 184, 0.2)"),
        yaxis=dict(gridcolor="rgba(148, 163, 184, 0.14)", zerolinecolor="rgba(148, 163, 184, 0.2)"),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    return fig


def plotly_monthly_revenue(monthly: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=monthly["order_month"],
            y=monthly["revenue"],
            mode="lines+markers",
            name="Revenue",
            line=dict(color=ACCENT_BLUE, width=3),
            marker=dict(size=7, color="#60A5FA"),
            fill="tozeroy",
            fillcolor="rgba(56, 189, 248, 0.12)",
            hovertemplate="<b>%{x}</b><br>Revenue: $%{y:,.2f}<extra></extra>",
        )
    )
    if not monthly.empty:
        peak = monthly.loc[monthly["revenue"].idxmax()]
        low = monthly.loc[monthly["revenue"].idxmin()]
        fig.add_trace(
            go.Scatter(
                x=[peak["order_month"]],
                y=[peak["revenue"]],
                mode="markers+text",
                name="Peak Month",
                text=[f"Peak ${peak['revenue']:,.0f}"],
                textposition="top center",
                marker=dict(size=12, color=TEAL, symbol="diamond"),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[low["order_month"]],
                y=[low["revenue"]],
                mode="markers+text",
                name="Lowest Month",
                text=[f"Low ${low['revenue']:,.0f}"],
                textposition="bottom center",
                marker=dict(size=12, color=CORAL, symbol="diamond"),
            )
        )
    _style_plotly(fig, "Monthly Revenue Trend")
    fig.update_yaxes(tickprefix="$", tickformat=",.0f")
    return fig


def plotly_mom_growth(monthly: pd.DataFrame) -> go.Figure:
    gdf = monthly.dropna(subset=["mom_growth_pct"])
    colors = [TEAL if v >= 0 else CORAL for v in gdf["mom_growth_pct"]]
    fig = go.Figure(
        go.Bar(
            x=gdf["order_month"],
            y=gdf["mom_growth_pct"],
            marker_color=colors,
            hovertemplate="<b>%{x}</b><br>MoM Growth: %{y:+.2f}%<extra></extra>",
        )
    )
    fig.add_hline(y=0, line_dash="dash", line_color="#94A3B8")
    _style_plotly(fig, "Month-over-Month Revenue Growth (%)")
    fig.update_yaxes(ticksuffix="%")
    return fig


def plotly_quarterly_revenue(quarterly: pd.DataFrame) -> go.Figure:
    fig = px.bar(
        quarterly,
        x="year_quarter",
        y="revenue",
        text="order_count",
        color="revenue",
        color_continuous_scale=["#1D4ED8", "#38BDF8"],
    )
    fig.update_traces(texttemplate="%{text} orders", textposition="outside")
    _style_plotly(fig, "Quarterly Revenue Comparison")
    fig.update_layout(coloraxis_showscale=False)
    fig.update_yaxes(tickprefix="$", tickformat=",.0f")
    return fig


def plotly_category_revenue(cat_df: pd.DataFrame) -> go.Figure:
    ordered = cat_df.sort_values("revenue", ascending=True)
    fig = go.Figure(
        go.Bar(
            y=ordered["category"],
            x=ordered["revenue"],
            orientation="h",
            marker_color=ACCENT_BLUE,
            text=[f"${r:,.0f} ({s:.1f}%)" for r, s in zip(ordered["revenue"], ordered["revenue_share_pct"])],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Revenue: $%{x:,.2f}<extra></extra>",
        )
    )
    _style_plotly(fig, "Revenue & Share by Category")
    fig.update_xaxes(tickprefix="$", tickformat=",.0f", range=[0, ordered["revenue"].max() * 1.25 if len(ordered) else 1])
    return fig


def plotly_top_products(top_df: pd.DataFrame) -> go.Figure:
    ordered = top_df.sort_values("revenue", ascending=True)
    fig = go.Figure(
        go.Bar(
            y=ordered["product_name"],
            x=ordered["revenue"],
            orientation="h",
            marker_color=TEAL,
            text=[f"${r:,.0f}" for r in ordered["revenue"]],
            textposition="outside",
        )
    )
    _style_plotly(fig, "Top 10 Products by Revenue", height=410)
    fig.update_xaxes(tickprefix="$", tickformat=",.0f", range=[0, ordered["revenue"].max() * 1.18 if len(ordered) else 1])
    return fig


def plotly_category_heatmap(pivot_df: pd.DataFrame) -> go.Figure:
    fig = px.imshow(
        pivot_df,
        labels=dict(x="Category", y="Order Month", color="Revenue ($)"),
        color_continuous_scale="Blues",
        aspect="auto",
    )
    _style_plotly(fig, "Monthly Category Performance Heatmap", height=440)
    return fig


def plotly_customer_segments(seg_summary: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Customer Share (%)",
            x=seg_summary["rfm_segment"],
            y=seg_summary["customer_share_pct"],
            marker_color="#60A5FA",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Revenue Share (%)",
            x=seg_summary["rfm_segment"],
            y=seg_summary["revenue_share_pct"],
            marker_color=TEAL,
        )
    )
    fig.update_layout(barmode="group")
    _style_plotly(fig, "Customer Segments: Population vs. Revenue Share")
    fig.update_yaxes(ticksuffix="%")
    return fig


def plotly_pareto(pareto_df: pd.DataFrame, pareto_summary: dict) -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=pareto_df["customer_pct"],
            y=pareto_df["total_spending"],
            name="Customer Spend ($)",
            marker_color="rgba(96, 165, 250, 0.55)",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=pareto_df["customer_pct"],
            y=pareto_df["cumulative_revenue_pct"],
            name="Cumulative Revenue (%)",
            line=dict(color=ACCENT_BLUE, width=3),
        ),
        secondary_y=True,
    )
    fig.add_hline(y=80, line_dash="dash", line_color=CORAL, secondary_y=True)
    fig.add_vline(x=10, line_dash="dot", line_color=AMBER, annotation_text=f"Top 10%: {pareto_summary.get('top_10_pct_share', 0):.1f}% rev")
    _style_plotly(fig, "Customer Revenue Pareto Curve", height=400)
    fig.update_xaxes(title_text="Cumulative % of Customers (Ranked)", ticksuffix="%")
    fig.update_yaxes(title_text="Customer Spend ($)", tickprefix="$", secondary_y=False)
    fig.update_yaxes(title_text="Cumulative Revenue (%)", ticksuffix="%", range=[0, 105], secondary_y=True)
    return fig


def plotly_spending_distribution(customer_df: pd.DataFrame) -> go.Figure:
    fig = px.histogram(
        customer_df,
        x="total_spending",
        nbins=30,
        color="rfm_segment",
        color_discrete_map=SEGMENT_COLORS,
    )
    _style_plotly(fig, "Customer Spending Distribution by RFM Segment", height=380)
    fig.update_xaxes(title_text="Total Spending ($)", tickprefix="$")
    fig.update_yaxes(title_text="Customer Count")
    return fig
