"""Shared presentation for the Streamlit pages."""

from html import escape

import streamlit as st

TEAL = "#61DCC5"
BLUE = "#8BB8F7"
PINK = "#FF909E"

STYLES = """
<style>
.block-container { max-width: 82rem; padding-top: 3rem; padding-bottom: 3rem; }
.workspace-title { font-weight: 700; font-size: 1.1rem; letter-spacing: -0.02em; }
.page-heading {
    background: linear-gradient(115deg, #172e3d, #152434 65%, #17362f);
    border: 1px solid #345262; border-left: 4px solid #61DCC5;
    border-radius: 16px; margin: 0 0 1.55rem; padding: clamp(1.1rem, 4vw, 2.45rem);
}
.page-heading h1 {
    font-size: clamp(1.65rem, 4vw, 3rem); line-height: 1.06;
    letter-spacing: -0.045em; margin: 0 0 .75rem; padding: 0; text-wrap: balance;
}
.page-heading p { color: #C3D6E0; max-width: 65ch; margin: 0; }
[data-testid="stMetric"] { min-width: 0; }
[data-testid="stMetricValue"] { font-size: clamp(1.25rem, 2.7vw, 1.95rem); }
[data-testid="stMetricLabel"] p { white-space: normal; }
@media (max-width: 720px) {
    .block-container { padding: 3.5rem 1rem 2rem; }
    [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        flex: 1 1 100%; min-width: 0; width: 100%;
    }
}
</style>
"""


def heading(title: str, description: str) -> None:
    st.html(
        f'<header class="page-heading"><h1>{escape(title)}</h1>'
        f"<p>{escape(description)}</p></header>"
    )


def yen(value: float) -> str:
    return f"¥{value:,.0f}"


def chart(figure, height: int = 380) -> None:
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=4, r=12, t=42, b=10),
        legend=dict(orientation="h", y=1.04, title_text=""),
        font=dict(color="#DAE8F0"),
    )
    figure.update_xaxes(automargin=True, gridcolor="#2a4050")
    figure.update_yaxes(automargin=True, gridcolor="#2a4050")
    st.plotly_chart(figure, config={"displayModeBar": False}, width="stretch")
