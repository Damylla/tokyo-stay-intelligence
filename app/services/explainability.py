"""Local Tree SHAP for the same preprocessed row used by the price predictor."""

import numpy as np
import pandas as pd
from scipy.sparse import issparse


def feature_label(name: str) -> str:
    return name.split("__", 1)[-1].replace("_", " ").capitalize()


def explain_prediction(model, model_input: pd.DataFrame) -> dict:
    if len(model_input) != 1:
        raise ValueError("A local explanation requires exactly one listing.")

    pipeline = model.regressor_
    preprocessor = pipeline.named_steps["preprocessor"]
    regressor = pipeline.named_steps["regressor"]
    names = preprocessor.get_feature_names_out()
    transformed = preprocessor.transform(model_input)

    # Use the same representation as the fitted pipeline, including sparse missing values.
    from shap import TreeExplainer

    explainer = TreeExplainer(
        regressor, feature_perturbation="tree_path_dependent", model_output="raw"
    )
    values = explainer(transformed)
    base = float(values.base_values[0])
    contributions = np.asarray(values.values[0], dtype=float)
    predicted_log = float(regressor.predict(transformed)[0])
    reconstructed_log = base + contributions.sum()
    predicted_price = float(model.predict(model_input)[0])
    reconstructed_price = float(np.expm1(reconstructed_log))
    verified = bool(
        np.isclose(reconstructed_log, predicted_log, rtol=1e-5, atol=1e-5)
        and np.isclose(reconstructed_price, predicted_price, rtol=1e-4, atol=0.01)
    )

    feature_values = transformed.toarray() if issparse(transformed) else np.asarray(transformed)
    table = pd.DataFrame(
        {
            "feature": names,
            "feature_label": [feature_label(name) for name in names],
            "feature_value": feature_values[0],
            "shap_value": contributions,
            "absolute_shap": np.abs(contributions),
            "direction": np.where(contributions > 0, "Increase", np.where(contributions < 0, "Decrease", "Neutral")),
        }
    ).sort_values("absolute_shap", ascending=False, kind="stable", ignore_index=True)

    return {
        "predicted_price": predicted_price,
        "base_value_log": base,
        "base_value_price": float(np.expm1(base)),
        "reconstructed_price": reconstructed_price,
        "reconstruction_error": abs(predicted_price - reconstructed_price),
        "feature_count": len(names),
        "verified": verified,
        "contributions": table,
    }
