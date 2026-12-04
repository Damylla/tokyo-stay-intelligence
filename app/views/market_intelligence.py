"""Browse observed prices and listing mix in the Tokyo snapshot."""

import logging

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.data import CLEAN_LISTINGS, read_market_snapshot, summary
from app.ui import BLUE, PINK, TEAL, chart, heading, yen

logger = logging.getLogger(__name__)
DISTRICT = "neighbourhood_cleansed"
ROOM = "room_type"
PRICE = "price_numeric"
GROUPS = {"Neighbourhood": DISTRICT, "Room type": ROOM}
LABELS = {
    DISTRICT: "Neighbourhood", ROOM: "Room type", PRICE: "Nightly asking price (JPY)",
    "listing_count": "Listings", "median_actual_price": "Median asking price (JPY)",
}


def render_market_intelligence() -> None:
    heading("Market Intelligence", "Compare nightly asking prices and listing supply across Tokyo neighbourhoods and room types.")

    if CLEAN_LISTINGS.is_file():
        try:
            listings = read_market_snapshot(CLEAN_LISTINGS, CLEAN_LISTINGS.stat().st_mtime_ns)
        except (ValueError, OSError):
            logger.exception("The local market snapshot could not be read.")
            st.warning("The local snapshot could not be read. Showing the published holdout summary.")
        else:
            if not listings.empty:
                render_snapshot(listings)
                return
            st.warning("The local snapshot contains no valid prices. Showing the published holdout summary.")
    render_holdout_summary()


def render_snapshot(listings: pd.DataFrame) -> None:
    st.caption(f"Source · Local cleaned Inside Airbnb snapshot · {len(listings):,} listings with a positive asking price")
    first, second = st.columns(2)
    districts = first.multiselect("Neighbourhoods", sorted(listings[DISTRICT].dropna().unique()))
    rooms = second.multiselect("Room types", sorted(listings[ROOM].dropna().unique()))
    filtered = listings
    if districts:
        filtered = filtered.loc[filtered[DISTRICT].isin(districts)]
    if rooms:
        filtered = filtered.loc[filtered[ROOM].isin(rooms)]
    if filtered.empty:
        st.info("No listings match these filters. Select different neighbourhoods or room types.")
        return

    first, second, third = st.columns(3)
    first.metric("Matching listings", f"{len(filtered):,}", border=True)
    second.metric("Median nightly price", yen(filtered[PRICE].median()), border=True)
    third.metric("Middle 50% of prices", f"{yen(filtered[PRICE].quantile(.25))}–{yen(filtered[PRICE].quantile(.75))}", border=True)

    group = GROUPS[st.radio("Compare by", GROUPS, horizontal=True)]
    breakdown = (
        filtered.groupby(group, observed=True)[PRICE]
        .agg(listing_count="size", median_actual_price="median")
        .reset_index()
    )
    show_breakdown(breakdown, group)
    st.subheader("Price distribution")
    counts, edges = np.histogram(np.log10(filtered[PRICE]), bins=48)
    figure = go.Figure(go.Bar(
        x=(edges[:-1] + edges[1:]) / 2, y=counts, width=np.diff(edges),
        customdata=np.column_stack((10 ** edges[:-1], 10 ** edges[1:])),
        hovertemplate="¥%{customdata[0]:,.0f}–¥%{customdata[1]:,.0f}<br>%{y:,} listings<extra></extra>",
        marker_color=BLUE,
    ))
    ticks = np.array([1, 3, 10, 30, 100, 300, 1000, 3000]) * 1000
    figure.update_xaxes(
        title=LABELS[PRICE], tickmode="array",
        tickvals=np.log10(ticks), ticktext=[yen(tick) for tick in ticks],
    )
    figure.update_yaxes(title="Listings")
    chart(figure)
    st.caption("Price bands are evenly spaced on a logarithmic scale.")


def render_holdout_summary() -> None:
    st.caption("Source · Published aggregate statistics from the host-aware holdout sample")
    st.info("Add the cleaned listings CSV from notebook 02 to explore the full snapshot and combine neighbourhood and room-type filters.")
    group = GROUPS[st.radio("Compare by", GROUPS, horizontal=True)]
    filename = "neighbourhood_metrics.csv" if group == DISTRICT else "room_type_metrics.csv"
    breakdown = summary(f"evaluation/{filename}").loc[:, [group, "listing_count", "median_actual_price"]]
    selected = st.multiselect(f"Filter by {LABELS[group].lower()}", breakdown[group].sort_values().tolist())
    if selected:
        breakdown = breakdown.loc[breakdown[group].isin(selected)]

    first, second = st.columns(2)
    first.metric("Listings in selection", f"{breakdown['listing_count'].sum():,}", border=True)
    second.metric("Groups in selection", len(breakdown), border=True)
    show_breakdown(breakdown, group)
    st.caption("Each median is calculated from observed prices within its group. The holdout sample covers a subset of the original listing snapshot.")


def show_breakdown(breakdown: pd.DataFrame, group: str) -> None:
    st.subheader("Price and supply by group")
    measure = st.radio("Rank by", ["Median asking price", "Listing count"], horizontal=True)
    x = "median_actual_price" if measure == "Median asking price" else "listing_count"
    ranked = breakdown.sort_values(x, ascending=False, kind="stable")
    top = ranked.head(15).iloc[::-1]
    figure = px.bar(
        top, x=x, y=group, orientation="h", labels=LABELS,
        hover_data={"listing_count": ":,d", "median_actual_price": ":,.0f"},
        color_discrete_sequence=[TEAL if x == "median_actual_price" else PINK],
    )
    chart(figure, max(315, 30 * len(top) + 85))
    if len(ranked) > len(top):
        st.caption("The chart shows the top 15 groups. Open the table for the complete selection.")
    with st.expander("Group statistics"):
        st.dataframe(
            ranked, hide_index=True, width="stretch",
            column_config={
                group: LABELS[group], "listing_count": "Listings",
                "median_actual_price": st.column_config.NumberColumn("Median price (JPY)", format="¥%d"),
            },
        )
