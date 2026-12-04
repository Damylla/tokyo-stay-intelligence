import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from streamlit.testing.v1 import AppTest
from xgboost import XGBRegressor

from app.data import ROOT, metadata
from app.services.explainability import explain_prediction
from app.services.model import predict_price


@pytest.fixture(scope="module")
def model():
    guests = np.tile(np.arange(1, 9), 16)
    categories = ["neighbourhood_cleansed", "room_type", "property_type"]
    inputs = pd.DataFrame(0, index=range(len(guests)), columns=metadata()["input_features"])
    inputs["accommodates"] = guests
    inputs["neighbourhood_cleansed"] = "Shinjuku Ku"
    inputs["room_type"] = "Entire home/apt"
    inputs["property_type"] = "Entire rental unit"
    preprocessor = ColumnTransformer([
        ("categorical", Pipeline([("encoder", OneHotEncoder(sparse_output=False))]), categories),
        ("numerical", "passthrough", ["accommodates"]),
    ])
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", XGBRegressor(n_estimators=32, max_depth=2, n_jobs=1)),
    ])
    return TransformedTargetRegressor(
        regressor=pipeline, func=np.log1p, inverse_func=np.expm1,
    ).fit(inputs, 3500 * guests)


def test_shap_reconstructs_each_listing(model):
    listing = {"neighbourhood_cleansed": "Shinjuku Ku", "room_type": "Entire home/apt",
               "property_type": "Entire rental unit", "accommodates": 2}
    first = predict_price(model, listing)
    second = predict_price(model, {**listing, "accommodates": 7})
    explanations = [explain_prediction(model, result["model_input"]) for result in (first, second)]
    for prediction, explanation in zip((first, second), explanations, strict=True):
        assert explanation["verified"]
        assert explanation["predicted_price"] == prediction["predicted_price"]
        assert explanation["reconstructed_price"] == pytest.approx(prediction["predicted_price"], rel=1e-4)
    assert explanations[0]["predicted_price"] != explanations[1]["predicted_price"]
    assert not np.allclose(
        explanations[0]["contributions"]["shap_value"],
        explanations[1]["contributions"]["shap_value"],
    )


def test_prediction_survives_navigation(model, tmp_path, monkeypatch):
    path = tmp_path / "test_model.joblib"
    joblib.dump(model, path)
    monkeypatch.setenv("TOKYO_MODEL_PATH", str(path))
    app = AppTest.from_string("""
import streamlit as st
from app.services.model import model_status
from app.views.explainable_ai import render_explainable_ai
from app.views.price_predictor import render_price_predictor
if st.radio("Page", ["Price Predictor", "Explainable AI"]) == "Price Predictor":
    render_price_predictor(*model_status())
else:
    render_explainable_ai(*model_status())
""", default_timeout=30).run()
    app.radio[0].set_value("Explainable AI").run()
    assert not app.exception
    assert "Generate an estimate" in app.info[0].value
    assert len(app.get("plotly_chart")) == 1

    app.radio[0].set_value("Price Predictor").run()
    app.button[0].click().run()
    assert not app.exception
    assert app.metric[0].label == "Estimated nightly asking price"

    app.radio[0].set_value("Explainable AI").run()
    assert not app.exception
    assert len(app.get("plotly_chart")) == 3
    assert "SHAP reconstruction verified" in app.success[0].value
    app.slider[0].set_value(2).run()
    assert not app.exception and app.success


def test_public_dashboards(monkeypatch, tmp_path):
    monkeypatch.setattr("app.views.market_intelligence.CLEAN_LISTINGS", tmp_path / "missing.csv")
    market = AppTest.from_file(ROOT / "streamlit_app.py", default_timeout=30).run()
    assert not market.exception and market.get("plotly_chart")
    market.radio[0].set_value("Room type").run()
    market.multiselect[0].set_value(["Entire home/apt"]).run()
    assert not market.exception
    assert market.metric[0].value == "5,641"

    performance = AppTest.from_string("""
from app.views.model_performance import render_model_performance
render_model_performance()
""", default_timeout=30).run()
    assert not performance.exception
    assert performance.metric[0].value == "¥10,084"
    next(field for field in performance.number_input if field.label == "Minimum listings per group").set_value(10000).run()
    assert not performance.exception
    assert "No groups meet" in performance.info[0].value
