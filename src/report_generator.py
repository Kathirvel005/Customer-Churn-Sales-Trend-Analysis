"""Data-grounded business recommendations, Markdown summary, and one-page PDF report generator."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def build_recommendations(
    kpis: dict[str, Any],
    extremes: dict[str, Any],
    category_df: pd.DataFrame,
    seg_summary: pd.DataFrame,
    pareto_summary: dict[str, Any],
) -> list[dict[str, str]]:
    """Generate evidence-based business recommendations derived strictly from calculated metrics."""
    recommendations: list[dict[str, str]] = []

    # 1. Customer Loyalty & VIP Retention (Pareto / Top 10% + At-Risk)
    top10_cnt = pareto_summary.get("top_10_pct_count", 0)
    top10_rev = pareto_summary.get("top_10_pct_revenue", 0.0)
    top10_share = pareto_summary.get("top_10_pct_share", 0.0)
    at_risk_row = seg_summary.loc[seg_summary["rfm_segment"] == "At-Risk Customers"]
    at_risk_cnt = int(at_risk_row["customer_count"].iloc[0]) if not at_risk_row.empty else 0
    at_risk_rev = float(at_risk_row["total_revenue"].iloc[0]) if not at_risk_row.empty else 0.0
    at_risk_share = float(at_risk_row["customer_share_pct"].iloc[0]) if not at_risk_row.empty else 0.0

    recommendations.append(
        {
            "title": "1. VIP Loyalty Program & At-Risk Win-Back",
            "finding": (
                f"Revenue is concentrated among high-value buyers, while {at_risk_cnt} customers "
                f"({at_risk_share:.1f}% of the base) show high recency gaps and churn risk."
            ),
            "evidence": (
                f"The top 10% of customers ({top10_cnt} buyers) generated ${top10_rev:,.2f} "
                f"({top10_share:.1f}% of recognized revenue). Meanwhile, At-Risk Customers represent "
                f"${at_risk_rev:,.2f} in historical spend."
            ),
            "action": (
                "Launch a tiered VIP loyalty program (early holiday access, free express shipping) for "
                "the top 10% cohort and trigger automated 30/60-day win-back offers for At-Risk accounts."
            ),
            "benefit": (
                "Protects core revenue concentration from churn and reactivates lapsed buyers with "
                "higher expected ROI than broad acquisition campaigns."
            ),
        }
    )

    # 2. Category Portfolio Optimization
    if not category_df.empty:
        top_cat = category_df.iloc[0]
        bot_cat = category_df.iloc[-1]
        recommendations.append(
            {
                "title": "2. Category Mix & Cross-Sell Optimization",
                "finding": (
                    f"{top_cat['category']} leads overall revenue generation, whereas {bot_cat['category']} "
                    f"contributes the smallest share of total sales."
                ),
                "evidence": (
                    f"{top_cat['category']} delivered ${top_cat['revenue']:,.2f} "
                    f"({top_cat['revenue_share_pct']:.1f}% share, AOV ${top_cat['avg_order_value']:,.2f}), "
                    f"compared to {bot_cat['category']} at ${bot_cat['revenue']:,.2f} "
                    f"({bot_cat['revenue_share_pct']:.1f}% share, AOV ${bot_cat['avg_order_value']:,.2f})."
                ),
                "action": (
                    f"Prioritize paid acquisition and bundle upsells around {top_cat['category']} anchor SKUs, "
                    f"and test targeted cross-sell bundles pairing {top_cat['category']} checkouts with "
                    f"{bot_cat['category']} add-ons."
                ),
                "benefit": (
                    "Increases basket size and lifts underperforming category attachment rates without "
                    "eroding margin through blanket discounting."
                ),
            }
        )

    # 3. Seasonal Demand Smoothing
    if extremes:
        best_m = extremes.get("best_month", "N/A")
        best_m_rev = extremes.get("best_month_revenue", 0.0)
        low_m = extremes.get("lowest_month", "N/A")
        low_m_rev = extremes.get("lowest_month_revenue", 0.0)
        ratio = (best_m_rev / low_m_rev) if low_m_rev > 0 else 0.0

        recommendations.append(
            {
                "title": "3. Counter-Seasonal Promotional Calendar",
                "finding": (
                    f"Sales exhibit strong seasonality, peaking in {best_m} and dipping sharply in {low_m}."
                ),
                "evidence": (
                    f"Peak monthly revenue in {best_m} reached ${best_m_rev:,.2f} "
                    f"({extremes.get('best_month_orders', 0)} orders), which is {ratio:.2f}x the "
                    f"{low_m} trough of ${low_m_rev:,.2f} ({extremes.get('lowest_month_orders', 0)} orders)."
                ),
                "action": (
                    f"Schedule targeted clearance bundles, loyalty bonus-point events, and email "
                    f"merchandising campaigns ahead of historically soft Q1/summer months ({low_m[:7]} pattern)."
                ),
                "benefit": (
                    "Smooths off-peak cash flow, improves inventory turnover outside Q4, and keeps "
                    "Potential/Regular customers engaged year-round."
                ),
            }
        )

    # 4. Return & Cancellation Leakage Control
    cancel_pct = kpis.get("cancellation_rate_pct", 0.0)
    return_pct = kpis.get("return_rate_pct", 0.0)
    non_rec = kpis.get("cancelled_orders", 0) + kpis.get("returned_orders", 0)
    recommendations.append(
        {
            "title": "4. Order Fulfilment & Return-Rate Reduction",
            "finding": (
                f"{non_rec} orders were cancelled or returned, creating preventable revenue leakage."
            ),
            "evidence": (
                f"Out of {kpis.get('total_all_orders', 0)} total valid orders, "
                f"{cancel_pct:.1f}% ({kpis.get('cancelled_orders', 0)}) were Cancelled and "
                f"{return_pct:.1f}% ({kpis.get('returned_orders', 0)}) were Returned."
            ),
            "action": (
                "Audit size/fit guides and product imagery in return-prone categories (e.g., Fashion) "
                "and add pre-dispatch order confirmation prompts for high-value shipments."
            ),
            "benefit": (
                "Recovers unrealized gross merchandise value and reduces reverse-logistics overhead."
            ),
        }
    )

    return recommendations


def generate_markdown_summary(
    output_path: str | Path,
    kpis: dict[str, Any],
    extremes: dict[str, Any],
    category_df: pd.DataFrame,
    seg_summary: pd.DataFrame,
    pareto_summary: dict[str, Any],
    recommendations: list[dict[str, str]],
    date_range_str: str,
) -> Path:
    """Write the business summary report in Markdown format."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    top_cat = category_df.iloc[0] if not category_df.empty else None
    vip_row = seg_summary.loc[seg_summary["rfm_segment"] == "VIP Customers"]
    vip_share = float(vip_row["revenue_share_pct"].iloc[0]) if not vip_row.empty else 0.0
    vip_cnt = int(vip_row["customer_count"].iloc[0]) if not vip_row.empty else 0

    rec_lines = []
    for rec in recommendations:
        rec_lines.append(
            f"### {rec['title']}\n"
            f"- **Observed Finding:** {rec['finding']}\n"
            f"- **Supporting Evidence:** {rec['evidence']}\n"
            f"- **Suggested Action:** {rec['action']}\n"
            f"- **Expected Benefit:** {rec['benefit']}\n"
        )

    content = f"""# E-Commerce Business Intelligence Summary Report

> **Dataset Disclosure:** This analysis is based on a **synthetic** e-commerce sales dataset covering **{date_range_str}** created for analytical demonstration. Figures represent simulated transactions, not actual company sales.

## 1. CONTEXT
This report summarizes recognized e-commerce sales performance, category dynamics, seasonal growth trends, RFM customer segmentation, and Pareto revenue concentration across **{kpis['total_all_orders']:,}** cleaned order records (**{kpis['total_orders']:,}** recognized non-cancelled/non-returned orders) from **{kpis['total_customers']:,}** active customers.

## 2. EXECUTIVE KPIs
| Metric | Value |
| :--- | ---: |
| **Total Recognized Revenue** | **${kpis['total_revenue']:,.2f}** |
| **Recognized Orders** | **{kpis['total_orders']:,}** |
| **Active Customers** | **{kpis['total_customers']:,}** |
| **Average Order Value (AOV)** | **${kpis['average_order_value']:,.2f}** |
| **Total Quantity Sold** | **{kpis['total_quantity_sold']:,} units** |
| **Revenue per Customer** | **${kpis['revenue_per_customer']:,.2f}** |
| **Cancellation / Return Rate** | **{kpis['cancellation_rate_pct']:.2f}% / {kpis['return_rate_pct']:.2f}%** |

## 3. KEY FINDINGS
- **Revenue & Seasonality Trends:** Monthly recognized revenue peaked in **{extremes.get('best_month', 'N/A')}** at **${extremes.get('best_month_revenue', 0):,.2f}** and hit its lowest point in **{extremes.get('lowest_month', 'N/A')}** at **${extremes.get('lowest_month_revenue', 0):,.2f}**. The strongest quarter was **{extremes.get('best_quarter', 'N/A')}** (**${extremes.get('best_quarter_revenue', 0):,.2f}**). Average month-over-month growth across the period was **{extremes.get('avg_mom_growth_pct', 0):+.2f}%** (highest MoM jump in **{extremes.get('max_mom_growth_month', 'N/A')}** at **{extremes.get('max_mom_growth_pct', 0):+.2f}%**).
- **Top-Performing Category:** **{top_cat['category'] if top_cat is not None else 'N/A'}** led all categories with **${top_cat['revenue']:,.2f}** (**{top_cat['revenue_share_pct']:.2f}%** of recognized revenue and **${top_cat['avg_order_value']:,.2f}** AOV).
- **Customer Value & Pareto Concentration:** The **top 10%** of customers (**{pareto_summary.get('top_10_pct_count', 0)}** buyers) contributed **${pareto_summary.get('top_10_pct_revenue', 0):,.2f}** (**{pareto_summary.get('top_10_pct_share', 0):.2f}%** of revenue), while the **top 20%** contributed **{pareto_summary.get('top_20_pct_share', 0):.2f}%**. **{pareto_summary.get('pareto_verdict', '')}**
- **RFM Segmentation:** **VIP Customers** ({vip_cnt} customers) accounted for **{vip_share:.2f}%** of total revenue.

## 4. RECOMMENDATIONS
{chr(10).join(rec_lines)}

## 5. NEXT STEPS
1. Integrate automated weekly RFM scoring into CRM email/retention workflows to flag customers entering the *At-Risk* window early.
2. Perform product-level margin and return-reason tracking so category optimization balances gross revenue with net contribution margin.
3. Build cohort retention and customer lifetime value (CLV) forecasting models as additional monthly transaction history accumulates.
"""
    path.write_text(content, encoding="utf-8")
    return path


def generate_one_page_pdf_report(
    output_path: str | Path,
    kpis: dict[str, Any],
    extremes: dict[str, Any],
    category_df: pd.DataFrame,
    seg_summary: pd.DataFrame,
    pareto_summary: dict[str, Any],
    recommendations: list[dict[str, str]],
    date_range_str: str,
    trend_chart_path: Optional[str | Path] = None,
    pareto_chart_path: Optional[str | Path] = None,
) -> Path:
    """Generate a crisp, single-page PDF executive report using ReportLab."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(path),
        pagesize=letter,
        leftMargin=26,
        rightMargin=26,
        topMargin=20,
        bottomMargin=18,
    )

    styles = getSampleStyleSheet()
    navy = colors.HexColor("#0A1128")
    blue = colors.HexColor("#1D4ED8")
    light_blue_bg = colors.HexColor("#EFF6FF")
    slate = colors.HexColor("#334155")
    border_col = colors.HexColor("#CBD5E1")

    title_style = ParagraphStyle(
        "TitleWhite", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=14, leading=16, textColor=colors.white
    )
    subtitle_style = ParagraphStyle(
        "SubWhite", parent=styles["Normal"], fontName="Helvetica", fontSize=8, leading=10, textColor=colors.HexColor("#CBD5E1")
    )
    section_style = ParagraphStyle(
        "SectionHdr", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=9.5, leading=11, textColor=navy, spaceBefore=4, spaceAfter=2
    )
    body_style = ParagraphStyle(
        "BodyCompact", parent=styles["Normal"], fontName="Helvetica", fontSize=7.8, leading=10.2, textColor=slate, spaceAfter=2
    )
    kpi_lbl = ParagraphStyle("KpiLbl", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=6.8, leading=8, textColor=colors.HexColor("#475569"), alignment=1)
    kpi_val = ParagraphStyle("KpiVal", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=10.5, leading=12, textColor=blue, alignment=1)

    elements = []

    # 1. Header Banner
    header_table = Table(
        [
            [
                Paragraph("E-Commerce Sales Trend & Customer Churn BI Report", title_style),
            ],
            [
                Paragraph(
                    f"Synthetic Dataset Analysis ({date_range_str}) | InternCircle Data Science & AI Project | Generated via Python & ReportLab",
                    subtitle_style,
                )
            ],
        ],
        colWidths=[560],
    )
    header_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), navy),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (0, 0), 7),
                ("BOTTOMPADDING", (0, 1), (0, 1), 7),
                ("TOPPADDING", (0, 1), (0, 1), 1),
            ]
        )
    )
    elements.append(header_table)
    elements.append(Spacer(1, 6))

    # 2. KPI Strip
    kpi_cards = [
        [
            Paragraph("RECOGNIZED REVENUE", kpi_lbl),
            Paragraph("RECOGNIZED ORDERS", kpi_lbl),
            Paragraph("ACTIVE CUSTOMERS", kpi_lbl),
            Paragraph("AVG ORDER VALUE", kpi_lbl),
            Paragraph("TOP 10% REV SHARE", kpi_lbl),
        ],
        [
            Paragraph(f"${kpis['total_revenue']:,.0f}", kpi_val),
            Paragraph(f"{kpis['total_orders']:,}", kpi_val),
            Paragraph(f"{kpis['total_customers']:,}", kpi_val),
            Paragraph(f"${kpis['average_order_value']:,.2f}", kpi_val),
            Paragraph(f"{pareto_summary.get('top_10_pct_share', 0):.1f}%", kpi_val),
        ],
    ]
    kpi_table = Table(kpi_cards, colWidths=[112, 112, 112, 112, 112])
    kpi_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), light_blue_bg),
                ("BOX", (0, 0), (-1, -1), 0.75, border_col),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, border_col),
                ("TOPPADDING", (0, 0), (-1, 0), 4),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 5),
            ]
        )
    )
    elements.append(kpi_table)
    elements.append(Spacer(1, 5))

    # 3. CONTEXT
    elements.append(Paragraph("CONTEXT", section_style))
    elements.append(
        Paragraph(
            f"This executive report evaluates transactional trends, category performance, and customer retention across a "
            f"<b>synthetic e-commerce dataset</b> spanning {date_range_str} ({kpis['total_all_orders']:,} valid orders; "
            f"{kpis['total_orders']:,} recognized orders after excluding {kpis['cancelled_orders']} Cancelled and "
            f"{kpis['returned_orders']} Returned orders). Insights support revenue growth, inventory focus, and churn prevention.",
            body_style,
        )
    )

    # 4. KEY FINDINGS
    top_cat = category_df.iloc[0] if not category_df.empty else None
    bot_cat = category_df.iloc[-1] if not category_df.empty else None
    vip_row = seg_summary.loc[seg_summary["rfm_segment"] == "VIP Customers"]
    at_risk_row = seg_summary.loc[seg_summary["rfm_segment"] == "At-Risk Customers"]
    vip_share = float(vip_row["revenue_share_pct"].iloc[0]) if not vip_row.empty else 0.0
    at_risk_cnt = int(at_risk_row["customer_count"].iloc[0]) if not at_risk_row.empty else 0

    elements.append(Paragraph("KEY FINDINGS", section_style))
    findings_bullets = [
        f"<b>Revenue &amp; Seasonality:</b> Revenue peaked in <b>{extremes.get('best_month')}</b> (${extremes.get('best_month_revenue', 0):,.0f}) and bottomed in <b>{extremes.get('lowest_month')}</b> (${extremes.get('lowest_month_revenue', 0):,.0f}); top quarter was <b>{extremes.get('best_quarter')}</b> (${extremes.get('best_quarter_revenue', 0):,.0f}). Average MoM growth: {extremes.get('avg_mom_growth_pct', 0):+.2f}%.",
        f"<b>Category Performance:</b> <b>{top_cat['category']}</b> led with ${top_cat['revenue']:,.0f} ({top_cat['revenue_share_pct']:.1f}% share, AOV ${top_cat['avg_order_value']:,.2f}), while <b>{bot_cat['category']}</b> trailed at ${bot_cat['revenue']:,.0f} ({bot_cat['revenue_share_pct']:.1f}% share).",
        f"<b>Customer Contribution &amp; Pareto:</b> Top 10% ({pareto_summary.get('top_10_pct_count', 0)} customers) drove <b>{pareto_summary.get('top_10_pct_share', 0):.1f}%</b> of revenue; top 20% drove <b>{pareto_summary.get('top_20_pct_share', 0):.1f}%</b>. VIPs account for {vip_share:.1f}% of spend, while {at_risk_cnt} customers are At-Risk.",
        f"<b>Order Quality &amp; Leakage:</b> Overall cancellation rate is {kpis['cancellation_rate_pct']:.1f}% and return rate is {kpis['return_rate_pct']:.1f}%, highlighting fulfillment and sizing optimization opportunities.",
    ]
    for b in findings_bullets:
        elements.append(Paragraph(f"• {b}", body_style))

    # 5. Embedded Visuals (Side by Side)
    chart_cells = []
    if trend_chart_path and Path(trend_chart_path).exists():
        chart_cells.append(Image(str(trend_chart_path), width=272, height=118))
    if pareto_chart_path and Path(pareto_chart_path).exists():
        chart_cells.append(Image(str(pareto_chart_path), width=272, height=118))
    if chart_cells:
        elements.append(Spacer(1, 3))
        if len(chart_cells) == 1:
            chart_tbl = Table([chart_cells], colWidths=[560])
        else:
            chart_tbl = Table([chart_cells], colWidths=[280, 280])
        chart_tbl.setStyle(
            TableStyle(
                [
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 2),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 2),
                ]
            )
        )
        elements.append(chart_tbl)
        elements.append(Spacer(1, 3))

    # 6. RECOMMENDATIONS
    elements.append(Paragraph("RECOMMENDATIONS", section_style))
    for rec in recommendations[:4]:
        elements.append(
            Paragraph(
                f"• <b>{rec['title']}:</b> {rec['evidence']} <i>Action:</i> {rec['action']} <i>Impact:</i> {rec['benefit']}",
                body_style,
            )
        )

    # 7. NEXT STEPS
    elements.append(Paragraph("NEXT STEPS", section_style))
    elements.append(
        Paragraph(
            "1) Automate weekly RFM scoring to trigger CRM win-back flows for At-Risk buyers; "
            "2) Track SKU-level gross margin &amp; return reasons alongside revenue; "
            "3) Extend analysis with cohort retention curves and predictive churn/CLV modeling.",
            body_style,
        )
    )

    doc.build(elements)
    return path
