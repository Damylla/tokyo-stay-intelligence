import numpy as np
import pandas as pd

from app.services.feature_engineering import (
    ORIGINAL_FEATURES,
    build_features
)

from app.services.model_loader import (
    load_model,
    get_input_features
)


BINARY_FEATURES = [
    "host_is_superhost",
    "host_identity_verified",
    "is_shared_bathroom",
    "has_wifi",
    "has_air_conditioning",
    "has_kitchen",
    "has_washer",
    "has_tv",
    "has_heating",
    "has_bathtub",
    "has_parking",
    "has_workspace",
    "has_refrigerator",
    "has_self_checkin",
    "has_bidet",
    "has_rice_maker",
    "has_microwave"
]


CATEGORICAL_FEATURES = [
    "neighbourhood_cleansed",
    "property_type",
    "room_type"
]


NUMERICAL_RANGES = {
    "latitude": (35.520940, 35.840760),
    "longitude": (139.056200, 139.912548),
    "accommodates": (1, 16),
    "bedrooms": (0, 30),
    "beds": (1, 40),
    "bathroom_count": (0, 19.5),
    "host_listings_count": (1, 1133),
    "hosts_time_as_host_years": (0, 15),
    "minimum_nights": (1, 180),
    "availability_365": (0, 365),
    "number_of_reviews": (0, 1910),
    "review_scores_rating": (1, 5),
    "reviews_per_month": (0.01, 50.76),
    "amenities_count": (0, 86)
}


OPTIONAL_FEATURES = {
    "bedrooms",
    "beds",
    "bathroom_count",
    "minimum_nights",
    "review_scores_rating",
    "reviews_per_month",
    "is_shared_bathroom"
}


def validate_listing(listing):
    """
    Validate original listing attributes.
    Return errors and domain warnings.
    """

    errors = []
    warnings = []

    missing = [
        feature
        for feature in ORIGINAL_FEATURES
        if feature not in listing
    ]

    if missing:
        errors.append(
            f"Missing features: {missing}"
        )
        return errors, warnings

    for feature in CATEGORICAL_FEATURES:

        value = listing[feature]

        if not isinstance(value, str) or not value.strip():
            errors.append(
                f"{feature} must be a non-empty string."
            )

    valid_room_types = [
        "Entire home/apt",
        "Private room",
        "Shared room",
        "Hotel room"
    ]

    if listing["room_type"] not in valid_room_types:
        errors.append("Invalid room type.")

    for feature in BINARY_FEATURES:

        value = listing[feature]

        if pd.isna(value):

            if feature not in OPTIONAL_FEATURES:
                errors.append(
                    f"{feature} cannot be missing."
                )

            continue

        if value not in (0, 1):
            errors.append(
                f"{feature} must be 0 or 1."
            )

    for feature, limits in NUMERICAL_RANGES.items():

        value = listing[feature]

        if pd.isna(value):

            if feature not in OPTIONAL_FEATURES:
                errors.append(
                    f"{feature} cannot be missing."
                )

            continue

        try:
            value = float(value)
        except (ValueError, TypeError):
            errors.append(
                f"{feature} must be numeric."
            )
            continue

        if not np.isfinite(value):
            errors.append(
                f"{feature} must be finite."
            )
            continue

        minimum, maximum = limits

        if not minimum <= value <= maximum:
            warnings.append(
                f"{feature} is outside the reference "
                f"range [{minimum}, {maximum}]."
            )

    if errors:
        return errors, warnings

    # Reject invalid physical or logical values
    if float(listing["accommodates"]) < 1:
        errors.append(
            "Guest capacity must be at least one."
        )

    if not 0 <= float(listing["availability_365"]) <= 365:
        errors.append(
            "Availability must be between 0 and 365."
        )

    nonnegative_features = [
        "bedrooms",
        "beds",
        "bathroom_count",
        "host_listings_count",
        "hosts_time_as_host_years",
        "number_of_reviews",
        "reviews_per_month",
        "amenities_count"
    ]

    for feature in nonnegative_features:

        value = listing[feature]

        if not pd.isna(value) and float(value) < 0:
            errors.append(
                f"{feature} cannot be negative."
            )

    if listing["room_type"] in [
        "Hotel room", "Shared room"
    ]:
        warnings.append(
            "This room type has limited representation "
            "in the holdout dataset."
        )

    selected_amenities = sum(
        int(listing[feature])
        for feature in BINARY_FEATURES
        if feature.startswith("has_")
    )

    if float(listing["amenities_count"]) < selected_amenities:
        errors.append(
            "Total amenity count cannot be smaller "
            "than the selected amenity count."
        )

    return errors, warnings


def predict_price(listing, model=None):
    """
    Generate a price estimate from original
    listing attributes without retraining.
    """

    errors, warnings = validate_listing(listing)

    if errors:
        raise ValueError(" | ".join(errors))

    if model is None:
        model = load_model()

    input_df = pd.DataFrame([listing])

    # Normalize numerical input types
    for feature in NUMERICAL_RANGES:
        input_df[feature] = pd.to_numeric(
            input_df[feature],
            errors="raise"
        ).astype(float)

    model_input = build_features(input_df)

    expected_features = get_input_features(model)

    if set(model_input.columns) != set(expected_features):
        raise ValueError(
            "Generated features do not match model schema."
        )

    model_input = model_input[expected_features]

    prediction = float(
        model.predict(model_input)[0]
    )

    if not np.isfinite(prediction) or prediction <= 0:
        raise ValueError(
            "Model returned an invalid price estimate."
        )

    return {
        "predicted_price": prediction,
        "warnings": warnings,
        "model_input": model_input,
        "input_feature_count": model_input.shape[1]
    }