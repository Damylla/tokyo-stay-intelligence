from pathlib import Path

import pandas as pd
import streamlit as st

from app.services.prediction import predict_price


PROJECT_ROOT = Path(__file__).resolve().parents[2]


AMENITIES = {
    "has_wifi": "Wi-Fi",
    "has_air_conditioning": "Air Conditioning",
    "has_kitchen": "Kitchen",
    "has_washer": "Washer",
    "has_tv": "TV",
    "has_heating": "Heating",
    "has_bathtub": "Bathtub",
    "has_parking": "Parking",
    "has_workspace": "Dedicated Workspace",
    "has_refrigerator": "Refrigerator",
    "has_self_checkin": "Self Check-in",
    "has_bidet": "Bidet",
    "has_rice_maker": "Rice Maker",
    "has_microwave": "Microwave"
}


@st.cache_data
def load_reference_data():

    return pd.read_csv(
        PROJECT_ROOT
        / "data/processed/ml/X_train.csv",
        usecols=[
            "neighbourhood_cleansed",
            "property_type",
            "room_type",
            "latitude",
            "longitude"
        ]
    )


def render_predictor(model):

    st.html("""
<div class="hero-section">
    <div class="hero-eyebrow">
        Interactive Price Intelligence
    </div>
    <div class="hero-title">
        Configure. Predict. Discover.
    </div>
    <div class="hero-description">
        Explore accommodation price estimates
        using our trained XGBoost model.
    </div>
</div>
""")

    reference = load_reference_data()

    listing = {}

    # ---------------------------------------------
    # Location
    # ---------------------------------------------

    st.subheader("01 / Location")

    neighbourhoods = sorted(
        reference["neighbourhood_cleansed"]
        .dropna()
        .unique()
        .tolist()
    )

    neighbourhood = st.selectbox(
        "Neighbourhood",
        neighbourhoods,
        index=neighbourhoods.index("Shinjuku Ku")
    )

    listing["neighbourhood_cleansed"] = neighbourhood

    location_reference = reference[
        reference["neighbourhood_cleansed"]
        == neighbourhood
    ]

    default_latitude = float(
        location_reference["latitude"].median()
    )

    default_longitude = float(
        location_reference["longitude"].median()
    )

    col1, col2 = st.columns(2)

    listing["latitude"] = col1.number_input(
        "Latitude",
        min_value=35.0,
        max_value=36.0,
        value=default_latitude,
        format="%.6f",
        key=f"latitude_{neighbourhood}"
    )

    listing["longitude"] = col2.number_input(
        "Longitude",
        min_value=139.0,
        max_value=140.0,
        value=default_longitude,
        format="%.6f",
        key=f"longitude_{neighbourhood}"
    )

    st.caption(
        "Default coordinates represent the median "
        "listing location in the selected neighbourhood. "
        "Adjust them for a specific property."
    )

    st.divider()

    # ---------------------------------------------
    # Property details
    # ---------------------------------------------

    st.subheader("02 / Property Details")

    room_types = sorted(
        reference["room_type"]
        .dropna()
        .unique()
        .tolist()
    )

    col1, col2 = st.columns(2)

    room_type = col1.selectbox(
        "Room Type",
        room_types,
        index=room_types.index("Entire home/apt")
    )

    listing["room_type"] = room_type

    property_types = sorted(
        reference.loc[
            reference["room_type"] == room_type,
            "property_type"
        ]
        .dropna()
        .unique()
        .tolist()
    )

    default_property = (
        property_types.index("Entire rental unit")
        if "Entire rental unit" in property_types
        else 0
    )

    listing["property_type"] = col2.selectbox(
        "Property Type",
        property_types,
        index=default_property,
        key=f"property_type_{room_type}"
    )

    col1, col2, col3, col4 = st.columns(4)

    listing["accommodates"] = col1.number_input(
        "Guest Capacity",
        min_value=1,
        max_value=16,
        value=4
    )

    listing["bedrooms"] = col2.number_input(
        "Bedrooms",
        min_value=0,
        max_value=13,
        value=2
    )

    listing["beds"] = col3.number_input(
        "Beds",
        min_value=1,
        max_value=40,
        value=2
    )

    listing["bathroom_count"] = col4.number_input(
        "Bathrooms",
        min_value=0.0,
        max_value=19.5,
        value=1.0,
        step=0.5
    )

    listing["is_shared_bathroom"] = int(
        st.checkbox("Shared Bathroom")
    )

    st.divider()

    # ---------------------------------------------
    # Host profile
    # ---------------------------------------------

    st.subheader("03 / Host Profile")

    col1, col2 = st.columns(2)

    listing["host_is_superhost"] = int(
        col1.checkbox(
            "Superhost",
            value=True
        )
    )

    listing["host_identity_verified"] = int(
        col2.checkbox(
            "Identity Verified",
            value=True
        )
    )

    col1, col2 = st.columns(2)

    listing["host_listings_count"] = col1.number_input(
        "Host Listings Count",
        min_value=1,
        max_value=1133,
        value=10
    )

    listing["hosts_time_as_host_years"] = col2.number_input(
        "Hosting Experience (Years)",
        min_value=0,
        max_value=15,
        value=3
    )

    st.divider()

    # ---------------------------------------------
    # Reviews and availability
    # ---------------------------------------------

    st.subheader("04 / Reviews & Availability")

    col1, col2 = st.columns(2)

    listing["minimum_nights"] = col1.number_input(
        "Minimum Nights",
        min_value=1,
        max_value=180,
        value=1
    )

    listing["availability_365"] = col2.slider(
        "Annual Availability (Days)",
        min_value=0,
        max_value=365,
        value=180
    )

    listing["number_of_reviews"] = st.number_input(
        "Number of Reviews",
        min_value=0,
        max_value=1910,
        value=50
    )

    if listing["number_of_reviews"] > 0:

        col1, col2 = st.columns(2)

        listing["review_scores_rating"] = col1.slider(
            "Review Rating",
            min_value=1.0,
            max_value=5.0,
            value=4.8,
            step=0.01
        )

        listing["reviews_per_month"] = col2.number_input(
            "Reviews per Month",
            min_value=0.01,
            max_value=50.76,
            value=2.0,
            step=0.1
        )

    else:

        listing["review_scores_rating"] = float("nan")

        listing["reviews_per_month"] = float("nan")

        st.info(
            "Review-related features will be treated "
            "as missing for listings without reviews."
        )

    st.divider()

    # ---------------------------------------------
    # Amenities
    # ---------------------------------------------

    st.subheader("05 / Amenities")

    columns = st.columns(3)

    for index, (feature, label) in enumerate(
        AMENITIES.items()
    ):

        with columns[index % 3]:

            listing[feature] = int(
                st.checkbox(
                    label,
                    value=feature != "has_parking",
                    key=feature
                )
            )

    selected_count = sum(
        listing[feature]
        for feature in AMENITIES
    )

    additional_amenities = st.number_input(
        "Additional Amenities",
        min_value=0,
        max_value=86 - selected_count,
        value=min(17, 86 - selected_count)
    )

    listing["amenities_count"] = (
        selected_count
        + additional_amenities
    )

    st.caption(
        f"Total amenities: {listing['amenities_count']}"
    )

    st.divider()

    # ---------------------------------------------
    # Prediction
    # ---------------------------------------------

    submitted = st.button(
        "Generate Price Estimate",
        type="primary",
        use_container_width=True
    )

    if submitted:

        st.session_state.pop(
            "latest_prediction",
            None
        )

        try:

            with st.spinner(
                "Generating model prediction..."
            ):

                result = predict_price(
                    listing,
                    model=model
                )

            st.session_state["latest_prediction"] = {
                "listing": listing.copy(),
                "result": result
            }

        except Exception as error:

            st.error(
                f"Prediction failed: {error}"
            )

    # ---------------------------------------------
    # Prediction results
    # ---------------------------------------------

    if "latest_prediction" in st.session_state:

        saved = st.session_state[
            "latest_prediction"
        ]

        result = saved["result"]

        saved_listing = saved["listing"]

        st.subheader("Your Price Intelligence")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Estimated Listing Price",
            f"{result['predicted_price']:,.2f}"
        )

        col2.metric(
            "Guest Capacity",
            saved_listing["accommodates"]
        )

        col3.metric(
            "Model Inputs",
            result["input_feature_count"]
        )

        st.caption(
            "Last submitted scenario: "
            f"{saved_listing['neighbourhood_cleansed']} | "
            f"{saved_listing['room_type']}"
        )

        for warning in result["warnings"]:

            st.warning(warning)

        if not result["warnings"]:

            st.success(
                "All input validation checks passed."
            )

        with st.expander(
            "Inspect Generated Model Features"
        ):

            st.dataframe(
                result["model_input"].T.rename(
                    columns={0: "Value"}
                ).astype(str),
                use_container_width=True
            )

        st.info(
            "This estimate reflects the last submitted "
            "configuration. Generate a new estimate "
            "after changing inputs."
        )

        st.warning(
            "This is an exploratory model estimate, "
            "not a guaranteed market price. "
            "Prediction accuracy varies across "
            "accommodation and price segments."
        )