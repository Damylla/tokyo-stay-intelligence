"""Display dynamic local explanations and the published global SHAP analysis."""

import logging

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.data import summary
from app.services.explainability import explain_prediction, feature_label
from app.ui import BLUE, PINK, TEAL, chart, heading, yen

logger = logging.getLogger(__name__)


def render_explainable_ai(model, unavailable: str | None = None) -> None:
    heading("Explainable AI", "See which features move a listing’s estimated price and which matter across the holdout sample.")
    st.subheader("Your prediction")
    saved = st.session_state.get("latest_prediction")
    if model is None:
        st.info(unavailable or "Add the trained model to enable local SHAP explanations.")
    elif saved is None or saved.get("model", model) is not model:
        st.info("Generate an estimate in Price Predictor to see a local SHAP explanation.")
    else:
        listing = saved["listing"]
        st.caption(f"{listing['neighbourhood_cleansed']} · {listing['room_type']} · {listing['accommodates']} guests")
        try:
            if "explanation" not in saved:
                with st.spinner("Calculating SHAP contributions…"):
                    saved["explanation"] = explain_prediction(model, saved["result"]["model_input"])
        except Exception:
            logger.exception("Local SHAP calculation failed.")
            st.error("The model could not explain this estimate. Generate a new estimate and try again.")
        else:
            render_local_explanation(saved["explanation"])

    st.subheader("Global feature importance")
    importance = summary("explainability/shap_feature_importance.csv").nlargest(12, "mean_abs_shap")
    importance = importance.assign(label=importance["feature"].map(feature_label))
    st.caption("Mean absolute Tree SHAP contributions across 1,000 holdout listings. Larger values indicate stronger model influence.")
    figure = px.bar(
        importance.iloc[::-1], x="mean_abs_shap", y="label", orientation="h",
        labels={"mean_abs_shap": "Mean absolute SHAP · log1p(price)", "label": "Feature"},
        color_discrete_sequence=[TEAL],
    )
    chart(figure, 420)


def render_local_explanation(explanation: dict) -> None:
    contributions = explanation["contributions"]
    first, second, third = st.columns(3)
    first.metric("Estimated price", yen(explanation["predicted_price"]), border=True)
    second.metric("Model reference price", yen(explanation["base_value_price"]), border=True)
    third.metric("Features explained", explanation["feature_count"], border=True)
    st.caption("The reference price is the back-transformed SHAP base value. Local contributions use log1p(price) and describe model behavior.")

    limit = min(25, len(contributions))
    top_n = st.slider("Features to display", 1, limit, min(12, limit)) if limit > 1 else limit
    top = contributions.head(top_n).iloc[::-1]
    figure = px.bar(
        top, x="shap_value", y="feature_label", orientation="h", color="direction",
        color_discrete_map={"Increase": TEAL, "Decrease": PINK, "Neutral": "#A7B7C7"},
        category_orders={"feature_label": top["feature_label"].tolist()},
        labels={"shap_value": "Contribution · log1p(price)", "feature_label": "Feature"},
        hover_data={"feature_value": ":.3f"},
    )
    figure.add_vline(x=0, line_color="#A7B7C7", line_dash="dash")
    chart(figure, max(360, top_n * 31))

    st.subheader("Prediction reconstruction")
    leaders = contributions.head(6)
    labels = ["Reference", *leaders["feature_label"], "Other features", "Prediction"]
    values = [explanation["base_value_log"], *leaders["shap_value"],
              contributions.iloc[len(leaders):]["shap_value"].sum(), 0]
    figure = go.Figure(go.Waterfall(
        orientation="h", y=labels, x=values,
        measure=["absolute", *["relative"] * (len(leaders) + 1), "total"],
        increasing={"marker": {"color": TEAL}}, decreasing={"marker": {"color": PINK}},
        totals={"marker": {"color": BLUE}},
    ))
    figure.update_layout(xaxis_title="log1p(price)", yaxis_autorange="reversed")
    chart(figure, 370)
    difference = explanation["reconstruction_error"]
    if explanation["verified"]:
        st.success(f"SHAP reconstruction verified. Absolute price difference ¥{difference:,.4f}.")
    else:
        st.warning(f"SHAP reconstruction exceeds the numerical tolerance. Absolute price difference ¥{difference:,.4f}.")

    with st.expander("All feature contributions"):
        st.dataframe(
            contributions[["feature", "feature_value", "shap_value", "direction"]],
            column_config={
                "feature": "Encoded feature", "feature_value": "Transformed value",
                "shap_value": "SHAP contribution", "direction": "Direction",
            }, hide_index=True, width="stretch",
        )
        st.download_button(
            "Download SHAP contributions", contributions.to_csv(index=False),
            "tokyo_shap_explanation.csv", "text/csv",
        )
