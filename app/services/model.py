"""Load the original fitted pipeline and predict from its original input schema."""

import logging
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from app.data import MODEL_PATH
from app.services.features import (
    add_geospatial_features,
    add_interaction_features,
    add_numerical_features,
)

logger = logging.getLogger(__name__)


@st.cache_resource(show_spinner=False)
def load_model(path: Path, modified_ns: int):
    # Joblib executes pickle payloads. Load only the owner's trusted local model.
    model = joblib.load(path)
    fitted_pipeline = model.regressor_
    fitted_pipeline.named_steps["preprocessor"].get_feature_names_out()
    fitted_pipeline.named_steps["regressor"].get_booster()
    return model


def model_status():
    model_path = Path(os.environ.get("TOKYO_MODEL_PATH", MODEL_PATH)).expanduser()
    if not model_path.is_file():
        return None, "Add your trained pipeline at artifacts/final_model.joblib to enable live predictions."
    try:
        return load_model(model_path, model_path.stat().st_mtime_ns), None
    except Exception:
        logger.exception("The fitted model could not be loaded.")
        return None, "The model could not be loaded. Check the file and the versions in requirements.txt."


def predict_price(model, listing: dict) -> dict:
    preprocessor = model.regressor_.named_steps["preprocessor"]
    columns = list(preprocessor.feature_names_in_)
    frame = pd.DataFrame([{key: np.nan if value is None else value for key, value in listing.items()}], columns=columns)
    add_numerical_features(frame)
    add_interaction_features(frame)
    add_geospatial_features(frame)
    model_input = frame.loc[:, columns]
    predicted_price = float(model.predict(model_input)[0])
    if not np.isfinite(predicted_price):
        raise ValueError("The model returned a non-finite price.")
    return {"predicted_price": predicted_price, "model_input": model_input}


def listing_categories(model) -> dict:
    preprocessor = model.regressor_.named_steps["preprocessor"]
    encoder = preprocessor.named_transformers_["categorical"].named_steps["encoder"]
    columns = next(columns for name, _, columns in preprocessor.transformers_ if name == "categorical")
    return dict(zip(columns, encoder.categories_, strict=True))
