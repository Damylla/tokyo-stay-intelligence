import numpy as np
import pandas as pd


LANDMARKS = {
    "tokyo_station": (35.6812, 139.7671),
    "shinjuku_station": (35.6909, 139.7003),
    "shibuya_station": (35.6580, 139.7016),
    "sensoji": (35.7148, 139.7967)
}


ORIGINAL_FEATURES = [
    "neighbourhood_cleansed",
    "latitude",
    "longitude",
    "property_type",
    "room_type",
    "accommodates",
    "bedrooms",
    "beds",
    "host_is_superhost",
    "host_listings_count",
    "hosts_time_as_host_years",
    "host_identity_verified",
    "minimum_nights",
    "availability_365",
    "number_of_reviews",
    "review_scores_rating",
    "reviews_per_month",
    "bathroom_count",
    "is_shared_bathroom",
    "amenities_count",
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


ENGINEERED_FEATURES = [
    "guests_per_bedroom",
    "guests_per_bed",
    "bathrooms_per_guest",
    "amenities_per_guest",
    "host_portfolio_log",
    "review_count_log",
    "availability_ratio",
    "has_reviews",
    "room_type_superhost",
    "room_type_kitchen",
    "capacity_amenities_interaction",
    "comfort_amenities_count",
    "kitchen_amenities_count",
    "work_friendly",
    "long_stay_friendly",
    "distance_to_tokyo_station_km",
    "distance_to_shinjuku_station_km",
    "distance_to_shibuya_station_km",
    "distance_to_sensoji_km",
    "nearest_landmark_distance_km",
    "nearest_landmark"
]


def safe_divide(numerator, denominator):
    """
    Divide while avoiding zero or invalid denominators.
    """

    return numerator.div(
        denominator.where(denominator > 0)
    )


def haversine_distance(lat1, lon1, lat2, lon2):
    """
    Calculate great-circle distance in kilometers.
    """

    earth_radius = 6371.0

    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)

    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    delta_lat = lat2 - lat1
    delta_lon = lon2 - lon1

    a = (
        np.sin(delta_lat / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(delta_lon / 2) ** 2
    )

    a = np.clip(a, 0, 1)

    c = 2 * np.arcsin(np.sqrt(a))

    return earth_radius * c


def build_features(data):
    """
    Reconstruct the engineered model features
    from original listing attributes.
    """

    missing_columns = [
        column
        for column in ORIGINAL_FEATURES
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing input features: {missing_columns}"
        )

    df = data[ORIGINAL_FEATURES].copy()

    # ------------------------------------------------
    # Ratio-based features
    # ------------------------------------------------

    df["guests_per_bedroom"] = safe_divide(
        df["accommodates"],
        df["bedrooms"]
    )

    df["guests_per_bed"] = safe_divide(
        df["accommodates"],
        df["beds"]
    )

    df["bathrooms_per_guest"] = safe_divide(
        df["bathroom_count"],
        df["accommodates"]
    )

    df["amenities_per_guest"] = safe_divide(
        df["amenities_count"],
        df["accommodates"]
    )

    # ------------------------------------------------
    # Distribution transformations
    # ------------------------------------------------

    df["host_portfolio_log"] = np.log1p(
        df["host_listings_count"]
    )

    df["review_count_log"] = np.log1p(
        df["number_of_reviews"]
    )

    df["availability_ratio"] = (
        df["availability_365"] / 365
    )

    df["has_reviews"] = (
        df["number_of_reviews"] > 0
    ).astype(int)

    # ------------------------------------------------
    # Interaction features
    # ------------------------------------------------

    df["room_type_superhost"] = (
        df["room_type"].astype(str)
        + "_"
        + df["host_is_superhost"].astype(int).astype(str)
    )

    df["room_type_kitchen"] = (
        df["room_type"].astype(str)
        + "_"
        + df["has_kitchen"].astype(int).astype(str)
    )

    df["capacity_amenities_interaction"] = (
        df["accommodates"]
        * df["amenities_count"]
    )

    # ------------------------------------------------
    # Amenity-based features
    # ------------------------------------------------

    comfort_columns = [
        "has_air_conditioning",
        "has_heating",
        "has_bathtub",
        "has_tv",
        "has_bidet"
    ]

    df["comfort_amenities_count"] = (
        df[comfort_columns].sum(axis=1)
    )

    kitchen_columns = [
        "has_kitchen",
        "has_refrigerator",
        "has_microwave",
        "has_rice_maker"
    ]

    df["kitchen_amenities_count"] = (
        df[kitchen_columns].sum(axis=1)
    )

    df["work_friendly"] = (
        (df["has_wifi"] == 1)
        & (df["has_workspace"] == 1)
    ).astype(int)

    df["long_stay_friendly"] = (
        (df["has_kitchen"] == 1)
        & (df["has_washer"] == 1)
        & (df["has_refrigerator"] == 1)
    ).astype(int)

    # ------------------------------------------------
    # Geospatial features
    # ------------------------------------------------

    distance_columns = []

    for landmark, coordinates in LANDMARKS.items():

        landmark_lat, landmark_lon = coordinates

        column_name = f"distance_to_{landmark}_km"

        df[column_name] = haversine_distance(
            df["latitude"],
            df["longitude"],
            landmark_lat,
            landmark_lon
        )

        distance_columns.append(column_name)

    df["nearest_landmark_distance_km"] = (
        df[distance_columns].min(axis=1)
    )

    df["nearest_landmark"] = (
        df[distance_columns]
        .idxmin(axis=1)
        .str.removeprefix("distance_to_")
        .str.removesuffix("_km")
    )

    # ------------------------------------------------
    # Final feature schema
    # ------------------------------------------------

    return df[
        ORIGINAL_FEATURES + ENGINEERED_FEATURES
    ]


def build_single_listing(listing):
    """
    Convert one listing dictionary into
    a model-ready DataFrame.
    """

    input_df = pd.DataFrame([listing])

    return build_features(input_df)