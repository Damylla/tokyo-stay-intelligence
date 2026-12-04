"""Inspect the original model's host-aware evaluation and error patterns."""

import plotly.express as px
import streamlit as st

from app.data import ROOT, metadata, summary
from app.ui import BLUE, TEAL, chart, heading, yen

BREAKDOWNS = {
    "Price segment": ("price_segment_metrics.csv", "price_segment"),
    "Neighbourhood": ("neighbourhood_metrics.csv", "neighbourhood_cleansed"),
    "Room type": ("room_type_metrics.csv", "room_type"),
}


def render_model_performance() -> None:
    heading("Model Performance", "Compare the tuned XGBoost model with the median baseline and inspect where it makes larger errors.")
    model = metadata()
    holdout = model["holdout_metrics"]
    st.caption(f"Host-separated holdout · {model['holdout_samples']:,} listings · {model['cv_folds']}-fold GroupKFold on training hosts")
    first, second, third, fourth = st.columns(4)
    first.metric("Holdout MAE", yen(holdout["mae"]), border=True)
    second.metric("Median absolute error", yen(holdout["median_ae"]), border=True)
    third.metric("MAE improvement over baseline", f"{holdout['baseline_improvement_pct']:.1f}%", border=True)
    fourth.metric("Holdout R²", f"{holdout['r2']:.3f}", border=True)

    comparison, segments, residuals = st.tabs(["Model comparison", "Error by group", "Residual diagnostics"])
    with comparison:
        render_comparison()
    with segments:
        render_breakdown()
    with residuals:
        render_residuals()
    st.caption("The model estimates asking price. The holdout R² and errors describe performance on this dataset snapshot.")


def render_comparison() -> None:
    comparison = summary("evaluation/holdout_metrics.csv")
    names = {"MAE": "mae", "RMSE": "rmse", "Median absolute error": "median_ae", "R²": "r2"}
    metric = st.selectbox("Evaluation metric", names)
    column = names[metric]
    figure = px.bar(
        comparison, x="model", y=column, color="model",
        labels={"model": "Model", column: metric if column == "r2" else f"{metric} (JPY)"},
        color_discrete_map={"Dummy Regressor": BLUE, "Tuned XGBoost": TEAL},
    )
    figure.update_layout(showlegend=False)
    chart(figure, 340)
    st.subheader("Cross-validation vs. holdout")
    st.dataframe(
        summary("evaluation/cv_vs_holdout.csv"), hide_index=True, width="stretch",
        column_config={
            "metric": "Metric", "cross_validation": "Mean cross-validation",
            "holdout": "Holdout", "difference": "Holdout − cross-validation",
        },
    )
    st.caption("MAE, RMSE and median absolute error are in JPY. R² is unitless.")


def render_breakdown() -> None:
    group = st.radio("Break down errors by", BREAKDOWNS, horizontal=True)
    filename, category = BREAKDOWNS[group]
    data = summary(f"evaluation/{filename}")
    minimum = st.number_input("Minimum listings per group", min_value=1, value=20, step=1)
    data = data.loc[data["listing_count"].ge(minimum)]
    if data.empty:
        st.info("No groups meet this minimum listing count.")
        return

    measures = {"MAE": "mae", "Median absolute error": "median_ae", "RMSE": "rmse", "Underprediction rate": "underprediction_pct"}
    metric = st.selectbox("Group error metric", measures)
    column = measures[metric]
    unit = "%" if column == "underprediction_pct" else "JPY"
    ranked = data.sort_values(column, ascending=False, kind="stable")
    figure = px.bar(
        ranked.head(15).iloc[::-1], x=column, y=category, orientation="h",
        hover_data={"listing_count": ":,d"},
        labels={column: f"{metric} ({unit})", category: group, "listing_count": "Listings"},
        color_discrete_sequence=[TEAL],
    )
    chart(figure, max(330, min(15, len(ranked)) * 31 + 80))
    if len(ranked) > 15:
        st.caption("The chart shows the 15 groups with the highest values. The table includes all eligible groups.")
    st.dataframe(
        ranked[[category, "listing_count", "mae", "median_ae", "rmse", "underprediction_pct"]],
        hide_index=True, width="stretch",
        column_config={
            category: group, "listing_count": "Listings",
            "mae": st.column_config.NumberColumn("MAE (JPY)", format="¥%d"),
            "median_ae": st.column_config.NumberColumn("Median absolute error (JPY)", format="¥%d"),
            "rmse": st.column_config.NumberColumn("RMSE (JPY)", format="¥%d"),
            "underprediction_pct": st.column_config.NumberColumn("Underprediction (%)", format="%.1f%%"),
        },
    )


def render_residuals() -> None:
    diagnostic = st.selectbox(
        "Diagnostic chart", ["Residual distribution", "Error concentration", "Sensitivity to extreme prices"]
    )
    filenames = {
        "Residual distribution": "residual_distribution.png",
        "Error concentration": "cumulative_error_concentration.png",
        "Sensitivity to extreme prices": "model_sensitivity_analysis.png",
    }
    st.image(str(ROOT / "visualizations" / filenames[diagnostic]), width="stretch")
    st.caption("Residual = actual price − predicted price. Positive residuals indicate underprediction.")
    with st.expander("Prediction bias statistics"):
        st.dataframe(summary("evaluation/prediction_bias_summary.csv"), hide_index=True, width="stretch")
