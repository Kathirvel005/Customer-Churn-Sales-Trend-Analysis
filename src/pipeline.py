"""End-to-end analytics pipeline runner.

Generates the synthetic dataset (if requested or missing), cleans and validates
records, engineers features, executes sales/category/customer/Pareto analyses,
exports CSV outputs, renders static charts, and builds Markdown + one-page PDF reports.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.customer_analysis import (
    compute_customer_metrics,
    compute_pareto_analysis,
    run_rfm_kmeans_validation,
    summarize_customer_segments,
)
from src.data_cleaning import clean_sales_data, load_sales_data, validate_sales_data
from src.data_generator import save_synthetic_dataset
from src.feature_engineering import compute_core_kpis, engineer_features
from src.report_generator import (
    build_recommendations,
    generate_markdown_summary,
    generate_one_page_pdf_report,
)
from src.sales_analysis import (
    compute_category_analysis,
    compute_month_category_pivot,
    compute_monthly_sales,
    compute_product_performance,
    compute_quarterly_sales,
    compute_weekday_sales,
    compute_yearly_sales,
    summarize_sales_extremes,
)
from src.visualizations import (
    plot_category_analysis,
    plot_customer_segmentation,
    plot_mom_revenue_growth,
    plot_month_category_heatmap,
    plot_monthly_order_volume,
    plot_monthly_revenue_trend,
    plot_order_status_and_spend_dist,
    plot_pareto_chart,
    plot_quarterly_revenue,
    plot_top_bottom_products,
    plot_weekday_sales,
)


def run_full_pipeline(
    project_root: str | Path = ".",
    regenerate_data: bool = True,
) -> dict[str, Any]:
    """Execute the full analytics workflow and persist all deliverables."""
    root = Path(project_root)
    data_path = root / "data" / "ecommerce_sales.csv"
    outputs_dir = root / "outputs"
    charts_dir = outputs_dir / "charts"
    reports_dir = root / "reports"

    outputs_dir.mkdir(parents=True, exist_ok=True)
    charts_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    if regenerate_data or not data_path.exists():
        save_synthetic_dataset(data_path)

    raw_df = load_sales_data(data_path)
    validation = validate_sales_data(raw_df)
    cleaned_df, cleaning_summary = clean_sales_data(raw_df)
    featured_df = engineer_features(cleaned_df)

    kpis = compute_core_kpis(featured_df)
    monthly = compute_monthly_sales(featured_df)
    quarterly = compute_quarterly_sales(featured_df)
    yearly = compute_yearly_sales(featured_df)
    weekday = compute_weekday_sales(featured_df)
    extremes = summarize_sales_extremes(monthly, quarterly)

    category_df = compute_category_analysis(featured_df)
    top_products, bottom_products = compute_product_performance(featured_df, top_n=10)
    month_cat_pivot = compute_month_category_pivot(featured_df)

    customer_df = compute_customer_metrics(featured_df)
    customer_df = run_rfm_kmeans_validation(customer_df)
    seg_summary = summarize_customer_segments(customer_df)
    pareto_df, pareto_summary = compute_pareto_analysis(customer_df)

    # Export CSV outputs
    monthly.to_csv(outputs_dir / "monthly_sales.csv", index=False)
    category_df.to_csv(outputs_dir / "category_analysis.csv", index=False)
    customer_df.to_csv(outputs_dir / "customer_segments.csv", index=False)
    pareto_df.to_csv(outputs_dir / "pareto_analysis.csv", index=False)

    # Generate charts
    trend_png = charts_dir / "monthly_revenue_trend.png"
    pareto_png = charts_dir / "pareto_chart.png"

    import matplotlib.pyplot as plt

    figs = [
        plot_monthly_revenue_trend(monthly, trend_png),
        plot_monthly_order_volume(monthly, charts_dir / "monthly_order_volume.png"),
        plot_quarterly_revenue(quarterly, charts_dir / "quarterly_revenue.png"),
        plot_weekday_sales(weekday, charts_dir / "weekday_sales.png"),
        plot_mom_revenue_growth(monthly, charts_dir / "mom_revenue_growth.png"),
        plot_category_analysis(category_df, charts_dir / "category_analysis.png"),
        plot_top_bottom_products(top_products, bottom_products, charts_dir / "product_performance.png"),
        plot_month_category_heatmap(month_cat_pivot, charts_dir / "monthly_category_heatmap.png"),
        plot_customer_segmentation(seg_summary, charts_dir / "customer_segmentation.png"),
        plot_pareto_chart(pareto_df, pareto_summary, pareto_png),
        plot_order_status_and_spend_dist(featured_df, customer_df, charts_dir / "eda_status_and_spend.png"),
    ]
    for f in figs:
        plt.close(f)

    date_min = featured_df["order_date"].min().strftime("%Y-%m-%d")
    date_max = featured_df["order_date"].max().strftime("%Y-%m-%d")
    date_range_str = f"{date_min} to {date_max}"

    recommendations = build_recommendations(kpis, extremes, category_df, seg_summary, pareto_summary)

    md_path = generate_markdown_summary(
        reports_dir / "business_summary.md",
        kpis=kpis,
        extremes=extremes,
        category_df=category_df,
        seg_summary=seg_summary,
        pareto_summary=pareto_summary,
        recommendations=recommendations,
        date_range_str=date_range_str,
    )
    pdf_path = generate_one_page_pdf_report(
        reports_dir / "ecommerce_business_report.pdf",
        kpis=kpis,
        extremes=extremes,
        category_df=category_df,
        seg_summary=seg_summary,
        pareto_summary=pareto_summary,
        recommendations=recommendations,
        date_range_str=date_range_str,
        trend_chart_path=trend_png,
        pareto_chart_path=pareto_png,
    )

    return {
        "validation": validation,
        "cleaning_summary": cleaning_summary,
        "kpis": kpis,
        "extremes": extremes,
        "yearly": yearly,
        "category_df": category_df,
        "seg_summary": seg_summary,
        "pareto_summary": pareto_summary,
        "recommendations": recommendations,
        "md_path": md_path,
        "pdf_path": pdf_path,
    }


if __name__ == "__main__":
    results = run_full_pipeline()
    cs = results["cleaning_summary"]
    kpis = results["kpis"]
    ps = results["pareto_summary"]
    print(f"Raw rows: {cs.raw_rows} -> Cleaned rows: {cs.cleaned_rows}")
    print(f"Total Recognized Revenue: ${kpis['total_revenue']:,.2f} across {kpis['total_orders']} orders and {kpis['total_customers']} customers")
    print(f"Pareto Top 10%: {ps['top_10_pct_share']}% | Top 20%: {ps['top_20_pct_share']}%")
    print(f"PDF Report: {results['pdf_path']}")
    print(f"Markdown Report: {results['md_path']}")
