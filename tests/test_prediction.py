import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))


from app.services.feature_engineering import (
    ORIGINAL_FEATURES
)

from app.services.prediction import (
    predict_price
)


def load_test_resources():

    model = joblib.load(
        PROJECT_ROOT /
        "artifacts/final_model.joblib"
    )

    X_test = pd.read_csv(
        PROJECT_ROOT /
        "data/processed/ml/X_test.csv"
    )

    return model, X_test


def test_prediction_consistency():

    model, X_test = load_test_resources()

    sample = X_test.sample(
        n=100,
        random_state=42
    )

    expected_predictions = model.predict(sample)

    service_predictions = []

    for _, row in sample.iterrows():

        listing = row[
            ORIGINAL_FEATURES
        ].to_dict()

        result = predict_price(
            listing,
            model=model
        )

        assert result["input_feature_count"] == 55

        service_predictions.append(
            result["predicted_price"]
        )

    service_predictions = np.array(
        service_predictions
    )

    np.testing.assert_allclose(
        service_predictions,
        expected_predictions,
        rtol=1e-5,
        atol=1e-3
    )

    max_difference = np.max(
        np.abs(
            service_predictions
            - expected_predictions
        )
    )

    print("\nPREDICTION CONSISTENCY TEST")
    print("=" * 60)

    print("Tested listings:", len(sample))
    print("Matching predictions: 100 / 100")
    print("Maximum difference:", max_difference)
    print("Status: PASS")


def test_invalid_inputs():

    model, X_test = load_test_resources()

    listing = X_test.iloc[0][
        ORIGINAL_FEATURES
    ].to_dict()

    invalid_cases = {
        "Zero guest capacity": {
            "accommodates": 0
        },

        "Negative guest capacity": {
            "accommodates": -2
        },

        "Invalid availability": {
            "availability_365": 500
        },

        "Invalid room type": {
            "room_type": "Unknown"
        },

        "Invalid binary value": {
            "has_wifi": 3
        }
    }

    print("\nINVALID INPUT TESTS")
    print("=" * 60)

    for case, changes in invalid_cases.items():

        invalid_listing = {
            **listing,
            **changes
        }

        try:

            predict_price(
                invalid_listing,
                model=model
            )

        except ValueError:
            print(f"{case}: PASS")

        else:
            raise AssertionError(
                f"{case}: FAIL"
            )


def test_synthetic_listing():

    model, _ = load_test_resources()

    listing = {
        "neighbourhood_cleansed": "Shinjuku Ku",
        "latitude": 35.6938,
        "longitude": 139.7034,
        "property_type": "Entire rental unit",
        "room_type": "Entire home/apt",
        "accommodates": 4,
        "bedrooms": 2,
        "beds": 2,
        "host_is_superhost": 1,
        "host_listings_count": 10,
        "hosts_time_as_host_years": 3,
        "host_identity_verified": 1,
        "minimum_nights": 1,
        "availability_365": 180,
        "number_of_reviews": 50,
        "review_scores_rating": 4.8,
        "reviews_per_month": 2.0,
        "bathroom_count": 1,
        "is_shared_bathroom": 0,
        "amenities_count": 30,
        "has_wifi": 1,
        "has_air_conditioning": 1,
        "has_kitchen": 1,
        "has_washer": 1,
        "has_tv": 1,
        "has_heating": 1,
        "has_bathtub": 1,
        "has_parking": 0,
        "has_workspace": 1,
        "has_refrigerator": 1,
        "has_self_checkin": 1,
        "has_bidet": 1,
        "has_rice_maker": 1,
        "has_microwave": 1
    }

    result = predict_price(
        listing,
        model=model
    )

    assert result["predicted_price"] > 0
    assert result["input_feature_count"] == 55

    print("\nSYNTHETIC LISTING TEST")
    print("=" * 60)

    print("Neighbourhood:", listing["neighbourhood_cleansed"])
    print("Room type:", listing["room_type"])
    print("Guest capacity:", listing["accommodates"])

    print(
        "Predicted price:",
        f"{result['predicted_price']:,.2f}"
    )

    print("Input features:", result["input_feature_count"])
    print("Warnings:", result["warnings"])
    print("Status: PASS")


if __name__ == "__main__":

    test_prediction_consistency()

    test_invalid_inputs()

    test_synthetic_listing()

    print("\n" + "=" * 60)
    print("ALL PREDICTION ENGINE TESTS PASSED")
    print("=" * 60)