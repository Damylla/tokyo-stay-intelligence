"""Paths and cached, read-only access to public project summaries."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
CLEAN_LISTINGS = ROOT / "data/processed/tokyo_listings_clean.csv"
MODEL_PATH = ARTIFACTS / "final_model.joblib"


@st.cache_data(show_spinner=False)
def _read_summary(relative_path: str, modified_ns: int) -> pd.DataFrame:
    return pd.read_csv(ARTIFACTS / relative_path)


def summary(relative_path: str) -> pd.DataFrame:
    return _read_summary(relative_path, (ARTIFACTS / relative_path).stat().st_mtime_ns)


@st.cache_data(show_spinner=False)
def metadata() -> dict:
    return json.loads((ARTIFACTS / "model_metadata.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def read_market_snapshot(path: Path, modified_ns: int) -> pd.DataFrame:
    columns = ["neighbourhood_cleansed", "room_type", "price_numeric"]
    data = pd.read_csv(path, usecols=columns)
    price = pd.to_numeric(data["price_numeric"], errors="coerce")
    return data.assign(price_numeric=price).loc[price.gt(0) & price.lt(float("inf"))]
