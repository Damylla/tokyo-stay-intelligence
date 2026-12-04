"""Feature transforms shared by notebook 05 and live inference."""

import numpy as np

TOKYO_LANDMARKS = {
    "tokyo_station": (35.6812, 139.7671),
    "shinjuku_station": (35.6909, 139.7003),
    "shibuya_station": (35.6580, 139.7016),
    "sensoji": (35.7148, 139.7967)
}
DISTANCE_FEATURES = [f"distance_to_{landmark}_km" for landmark in TOKYO_LANDMARKS]


def safe_divide(numerator, denominator):
    return numerator.div(
        denominator.where(denominator > 0)
    ).replace([np.inf, -np.inf], np.nan)


def haversine_distance(lat1, lon1, lat2, lon2):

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


def add_numerical_features(listings):
    listings["guests_per_bedroom"] = safe_divide(
        listings["accommodates"],
        listings["bedrooms"]
    )

    listings["guests_per_bed"] = safe_divide(
        listings["accommodates"],
        listings["beds"]
    )

    listings["bathrooms_per_guest"] = safe_divide(
        listings["bathroom_count"],
        listings["accommodates"]
    )

    listings["amenities_per_guest"] = safe_divide(
        listings["amenities_count"],
        listings["accommodates"]
    )

    listings["host_portfolio_log"] = np.log1p(
        listings["host_listings_count"]
    )

    listings["review_count_log"] = np.log1p(
        listings["number_of_reviews"]
    )

    listings["availability_ratio"] = (
        listings["availability_365"] / 365
    )

    listings["has_reviews"] = (
        listings["number_of_reviews"] > 0
    ).astype(int)


def add_interaction_features(listings):
    listings["room_type_superhost"] = (
        listings["room_type"].astype(str)
        + "_"
        + listings["host_is_superhost"].astype(str)
    )

    listings["room_type_kitchen"] = (
        listings["room_type"].astype(str)
        + "_"
        + listings["has_kitchen"].astype(str)
    )

    listings["capacity_amenities_interaction"] = (
        listings["accommodates"]
        * listings["amenities_count"]
    )

    comfort_amenities = [
        "has_air_conditioning",
        "has_heating",
        "has_bathtub",
        "has_tv",
        "has_bidet"
    ]

    kitchen_amenities = [
        "has_kitchen",
        "has_refrigerator",
        "has_microwave",
        "has_rice_maker"
    ]

    listings["comfort_amenities_count"] = (
        listings[comfort_amenities].sum(axis=1)
    )

    listings["kitchen_amenities_count"] = (
        listings[kitchen_amenities].sum(axis=1)
    )

    listings["work_friendly"] = (
        (listings["has_wifi"] == 1)
        & (listings["has_workspace"] == 1)
    ).astype(int)

    listings["long_stay_friendly"] = (
        (listings["has_kitchen"] == 1)
        & (listings["has_washer"] == 1)
        & (listings["has_refrigerator"] == 1)
    ).astype(int)


def add_geospatial_features(listings):
    for landmark, (lat, lon) in TOKYO_LANDMARKS.items():

        listings[f"distance_to_{landmark}_km"] = (
            haversine_distance(
                listings["latitude"],
                listings["longitude"],
                lat,
                lon
            )
        )

    distances = listings[DISTANCE_FEATURES]
    listings["nearest_landmark_distance_km"] = distances.min(axis=1)
    valid = distances.notna().any(axis=1)
    listings["nearest_landmark"] = (
        distances.loc[valid]
        .idxmin(axis=1)
        .map(dict(zip(DISTANCE_FEATURES, TOKYO_LANDMARKS, strict=True)))
    )
