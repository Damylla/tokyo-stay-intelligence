"""Collect a listing scenario and keep its prediction across Streamlit pages."""

import logging

import streamlit as st

from app.services.model import listing_categories, predict_price
from app.ui import heading, yen

logger = logging.getLogger(__name__)
AMENITIES = {
    "has_wifi": "Wi-Fi", "has_air_conditioning": "Air conditioning",
    "has_kitchen": "Kitchen", "has_washer": "Washer", "has_tv": "TV",
    "has_heating": "Heating", "has_bathtub": "Bathtub", "has_parking": "Parking",
    "has_workspace": "Workspace", "has_refrigerator": "Refrigerator",
    "has_self_checkin": "Self check-in", "has_bidet": "Bidet",
    "has_rice_maker": "Rice maker", "has_microwave": "Microwave",
}


def render_price_predictor(model, unavailable: str | None = None, *, explanation_page=None) -> None:
    heading("Price Predictor", "Estimate the nightly asking price for a Tokyo short-term rental.")
    if model is None:
        st.info(unavailable)
        return

    categories = listing_categories(model)
    with st.form("listing"):
        first, second, third = st.columns(3)
        neighbourhood = first.selectbox("Neighbourhood", categories["neighbourhood_cleansed"])
        room_type = second.selectbox("Room type", categories["room_type"])
        property_type = third.selectbox("Property type", categories["property_type"])
        guests = first.number_input("Guests", min_value=1, value=2, step=1)
        bedrooms = second.number_input("Bedrooms", min_value=0, value=1, step=1)
        beds = third.number_input("Beds", min_value=0, value=1, step=1)
        bathrooms = first.number_input("Bathrooms", min_value=0.0, value=1.0, step=0.5)
        minimum_nights = second.number_input("Minimum nights", min_value=1, value=1, step=1)
        shared = third.checkbox("Shared bathroom")

        selected = st.multiselect("Amenities", list(AMENITIES), format_func=AMENITIES.get)
        other_amenities = st.number_input("Other amenities", min_value=0, value=0, step=1)
        with st.expander("Location, host and review details"):
            st.caption("Leave optional values blank to use the fitted pipeline’s missing-value handling.")
            left, right = st.columns(2)
            latitude = left.number_input("Latitude", -90.0, 90.0, value=None, format="%.5f")
            longitude = right.number_input("Longitude", -180.0, 180.0, value=None, format="%.5f")
            availability = left.number_input("Available days per year", 0, 365, value=None, step=1)
            tenure = right.number_input("Years hosting", min_value=0, value=None, step=1)
            portfolio = left.number_input("Host listing count", min_value=1, value=None, step=1)
            reviews = right.number_input("Number of reviews", min_value=0, value=0, step=1)
            rating = left.number_input("Review rating", 0.0, 5.0, value=None, step=0.1)
            monthly = right.number_input("Reviews per month", min_value=0.0, value=None, step=0.1)
            superhost = left.checkbox("Superhost")
            verified = right.checkbox("Host identity verified")
        submitted = st.form_submit_button("Estimate nightly price", type="primary")

    if submitted:
        st.session_state.pop("latest_prediction", None)
        if (latitude is None) != (longitude is None):
            st.error("Enter both coordinates or leave both blank.")
            return
        listing = {
            "neighbourhood_cleansed": neighbourhood, "room_type": room_type,
            "property_type": property_type, "accommodates": guests, "bedrooms": bedrooms,
            "beds": beds, "bathroom_count": bathrooms, "minimum_nights": minimum_nights,
            "is_shared_bathroom": int(shared),
            "amenities_count": len(selected) + other_amenities,
            "latitude": latitude, "longitude": longitude, "availability_365": availability,
            "hosts_time_as_host_years": tenure, "host_listings_count": portfolio,
            "number_of_reviews": reviews, "review_scores_rating": rating, "reviews_per_month": monthly,
            "host_is_superhost": int(superhost), "host_identity_verified": int(verified),
            **{name: int(name in selected) for name in AMENITIES},
        }
        try:
            result = predict_price(model, listing)
        except Exception:
            logger.exception("Listing prediction failed.")
            st.error("The saved model could not estimate this listing. Check the model export and its inputs.")
            return
        st.session_state.latest_prediction = {"listing": listing, "result": result, "model": model}

    saved = st.session_state.get("latest_prediction")
    if saved is not None and saved.get("model") is model:
        listing = saved["listing"]
        with st.container(border=True):
            st.metric("Estimated nightly asking price", yen(saved["result"]["predicted_price"]))
            st.caption(f"{listing['neighbourhood_cleansed']} · {listing['room_type']} · {listing['accommodates']} guests")
            if explanation_page is not None:
                st.page_link(explanation_page, label="Explain this prediction", icon=":material/insights:")
