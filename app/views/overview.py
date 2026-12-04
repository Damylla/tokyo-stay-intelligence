from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[2]

ARTIFACT_DIR = PROJECT_ROOT / "artifacts"


def render_overview(metadata):

    holdout = metadata["holdout_metrics"]

    explainability = metadata["explainability"]

    total_listings = (
        metadata["training_samples"]
        + metadata["holdout_samples"]
    )

    # ---------------------------------------------
    # Hero section
    # ---------------------------------------------

    st.html("""
<div class="hero-section">
    <div class="hero-eyebrow">
        Accommodation Intelligence Platform
    </div>
    <div class="hero-title">
        Discover Tokyo<br>
        through data.
    </div>
    <div class="hero-description">
        Explore accommodation pricing through machine learning,
        geographical analytics, and explainable artificial intelligence.
    </div>
</div>
""")
    # ---------------------------------------------
    # Main project metrics
    # ---------------------------------------------

    st.markdown(
        '<div class="section-label">'
        '01 / PROJECT OVERVIEW</div>',
        unsafe_allow_html=True
    )

    st.subheader("Intelligence at a glance")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Listings Analyzed",
        f"{total_listings:,}"
    )

    col2.metric(
        "Model Inputs",
        len(metadata["input_features"])
    )

    col3.metric(
        "MAE Improvement",
        f"{holdout['baseline_improvement_pct']:.2f}%"
    )

    col4.metric(
        "Engineered Importance",
        f"{explainability['engineered_importance_share_pct']:.2f}%"
    )

    st.divider()

    # ---------------------------------------------
    # Model intelligence
    # ---------------------------------------------

    st.markdown(
        '<div class="section-label">'
        '02 / MODEL INTELLIGENCE</div>',
        unsafe_allow_html=True
    )

    st.subheader("What drives accommodation prices?")

    left, right = st.columns([3, 2])

    with left:

        importance_path = (
            ARTIFACT_DIR
            / "explainability"
            / "shap_feature_importance.csv"
        )

        importance = pd.read_csv(
            importance_path
        )

        importance = (
            importance
            .nlargest(10, "mean_abs_shap")
            .sort_values("mean_abs_shap")
            .copy()
        )

        importance["feature_label"] = (
            importance["feature"]
            .str.split("__", n=1)
            .str[-1]
            .str.replace("_", " ")
            .str.title()
        )

        fig = px.bar(
            importance,
            x="mean_abs_shap",
            y="feature_label",
            orientation="h",
            color="mean_abs_shap",
            color_continuous_scale=[
                "#1e3a5f",
                "#2dd4bf"
            ],
            labels={
                "mean_abs_shap": "Mean Absolute SHAP",
                "feature_label": "Feature"
            }
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            coloraxis_showscale=False,
            height=440,
            margin=dict(
                l=10, r=10, t=20, b=10
            ),
            yaxis_title=None
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "SHAP importance is measured on "
            "the log1p prediction scale."
        )

    with right:

        st.markdown("#### Feature Engineering")

        origin_path = (
            ARTIFACT_DIR
            / "explainability"
            / "feature_origin_summary.csv"
        )

        origin = pd.read_csv(origin_path)

        fig = px.pie(
            origin,
            names="feature_origin",
            values="importance_share_pct",
            hole=0.72,
            color="feature_origin",
            color_discrete_map={
                "Engineered": "#2dd4bf",
                "Original": "#334155"
            }
        )

        fig.update_traces(
            textinfo="percent",
            textposition="inside"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=340,
            margin=dict(
                l=10, r=10, t=10, b=10
            ),
            legend=dict(
                orientation="h",
                y=-0.1
            )
        )

        fig.add_annotation(
            text=(
                f"{explainability['engineered_importance_share_pct']:.1f}%"
            ),
            x=0.5,
            y=0.5,
            font=dict(
                size=27,
                color="#2dd4bf"
            ),
            showarrow=False
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "Normalized mean absolute SHAP "
            "importance by feature origin."
        )

    st.divider()

    # ---------------------------------------------
    # Model performance
    # ---------------------------------------------

    st.markdown(
        '<div class="section-label">'
        '03 / MODEL PERFORMANCE</div>',
        unsafe_allow_html=True
    )

    st.subheader("Validated model performance")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Holdout MAE",
        f"{holdout['mae']:,.2f}"
    )

    col2.metric(
        "Holdout RMSE",
        f"{holdout['rmse']:,.2f}"
    )

    col3.metric(
        "Median Absolute Error",
        f"{holdout['median_ae']:,.2f}"
    )

    col4.metric(
        "Holdout R²",
        f"{holdout['r2']:.4f}"
    )

    st.warning(
        "Model reliability varies significantly "
        "across price segments. Extreme luxury "
        "listings are particularly difficult "
        "to predict."
    )

    st.divider()

    # ---------------------------------------------
    # Technology stack
    # ---------------------------------------------

    st.markdown(
        '<div class="section-label">'
        '04 / TECHNOLOGY STACK</div>',
        unsafe_allow_html=True
    )

    st.subheader("Built with data science")

    technologies = [
        ("Python", "Data science"),
        ("PostgreSQL", "Database analytics"),
        ("XGBoost", "Machine learning"),
        ("SHAP", "Explainable AI"),
        ("Streamlit", "Application")
    ]

    columns = st.columns(len(technologies))

    for column, (name, description) in zip(
        columns,
        technologies
    ):

        with column:

            st.markdown(f"**{name}**")
            st.caption(description)

    st.divider()

    st.caption(
        "Tokyo Stay Intelligence | "
        "Machine Learning Portfolio Project"
    )