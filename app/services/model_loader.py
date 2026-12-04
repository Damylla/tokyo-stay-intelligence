import json
from pathlib import Path

import joblib
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[2]

ARTIFACT_DIR = PROJECT_ROOT / "artifacts"

MODEL_PATH = ARTIFACT_DIR / "final_model.joblib"

METADATA_PATH = ARTIFACT_DIR / "model_metadata.json"


@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model artifact not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


@st.cache_data
def load_model_metadata():

    with METADATA_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def get_model_components(model):

    pipeline = model.regressor_

    preprocessor = pipeline.named_steps[
        "preprocessor"
    ]

    regressor = pipeline.named_steps[
        "regressor"
    ]

    return preprocessor, regressor


def get_input_features(model):

    preprocessor, _ = get_model_components(
        model
    )

    return list(
        preprocessor.feature_names_in_
    )