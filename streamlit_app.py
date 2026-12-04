"""Streamlit entry point for Tokyo Stay Intelligence."""

import streamlit as st

from app.services.model import model_status
from app.ui import STYLES
from app.views.explainable_ai import render_explainable_ai
from app.views.market_intelligence import render_market_intelligence
from app.views.model_performance import render_model_performance
from app.views.price_predictor import render_price_predictor

st.set_page_config(page_title="Tokyo Stay Intelligence", page_icon=":material/location_city:", layout="wide")
st.html(STYLES)
with st.sidebar:
    st.html('<div class="workspace-title">Tokyo Stay Intelligence</div>')
    st.caption("Tokyo short-term rental analytics")


def price_predictor():
    render_price_predictor(*model_status(), explanation_page=explanation_page)


def explainable_ai():
    render_explainable_ai(*model_status())


explanation_page = st.Page(explainable_ai, title="Explainable AI", icon=":material/insights:", url_path="explainable-ai")
page = st.navigation([
    st.Page(render_market_intelligence, title="Market Intelligence", icon=":material/monitoring:", default=True),
    st.Page(price_predictor, title="Price Predictor", icon=":material/calculate:", url_path="price-predictor"),
    explanation_page,
    st.Page(render_model_performance, title="Model Performance", icon=":material/query_stats:", url_path="model-performance"),
])
page.run()
