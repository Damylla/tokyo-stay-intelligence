import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))


from app.services.feature_engineering import (
    build_features,
    ORIGINAL_FEATURES,
    ENGINEERED_FEATURES
)


def test_feature_consistency():

    X_train = pd.read_csv(
        PROJECT_ROOT /
        "data/processed/ml/X_train.csv"
    )

    rebuilt_features = build_features(
        X_train[ORIGINAL_FEATURES]
    )

    assert rebuilt_features.shape == X_train.shape

    assert list(rebuilt_features.columns) == list(
        X_train.columns
    )

    results = []

    for feature in ENGINEERED_FEATURES:

        expected = X_train[feature]
        calculated = rebuilt_features[feature]

        if pd.api.types.is_numeric_dtype(expected):

            matches = np.isclose(
                expected.to_numpy(dtype=float),
                calculated.to_numpy(dtype=float),
                rtol=1e-6,
                atol=1e-6,
                equal_nan=True
            )

        else:

            matches = (
                expected.fillna("__MISSING__")
                == calculated.fillna("__MISSING__")
            ).to_numpy()

        results.append({
            "feature": feature,
            "matching_rows": int(matches.sum()),
            "total_rows": len(expected),
            "match_pct": matches.mean() * 100,
            "status": (
                "PASS" if matches.all()
                else "FAIL"
            )
        })

    results_df = pd.DataFrame(results)

    print("\nFEATURE ENGINEERING CONSISTENCY TEST")
    print("=" * 80)

    print(
        results_df.round(4).to_string(index=False)
    )

    failed = results_df[
        results_df["status"] == "FAIL"
    ]

    print("\nTotal original features:", len(ORIGINAL_FEATURES))

    print("Total engineered features:", len(ENGINEERED_FEATURES))

    print("Total model inputs:", rebuilt_features.shape[1])

    print(
        "Passed feature checks:",
        len(results_df) - len(failed),
        "/",
        len(results_df)
    )

    assert failed.empty, (
        "Feature consistency failed: "
        + ", ".join(failed["feature"])
    )

    print("\nAll feature consistency tests passed.")


if __name__ == "__main__":

    test_feature_consistency()