"""
Results dashboard: reads logged events from Redis and shows CTR by variant,
along with a basic significance check so you're not declaring a "winner"
off noise. Run with: streamlit run src/dashboard/app.py
"""

import pandas as pd
import plotly.express as px
import streamlit as st
from scipy.stats import chi2_contingency

from src.logging.event_logger import read_all_events

st.set_page_config(page_title="Recommendation A/B test results", layout="wide")
st.title("Recommendation engine: A/B test results")

events = read_all_events()

if not events:
    st.info("No events logged yet. Run `python data/simulate_traffic.py` first.")
    st.stop()

df = pd.DataFrame(events)

impressions = df[df["type"] == "impression"]
clicks = df[df["type"] == "click"]

summary = (
    impressions.groupby("variant")
    .size()
    .rename("impressions")
    .to_frame()
    .join(clicks.groupby("variant").size().rename("clicks"), how="left")
    .fillna(0)
)
summary["clicks"] = summary["clicks"].astype(int)
summary["ctr"] = (summary["clicks"] / summary["impressions"] * 100).round(2)

col1, col2 = st.columns([2, 1])

with col1:
    fig = px.bar(
        summary.reset_index(),
        x="variant",
        y="ctr",
        text="ctr",
        title="Click-through rate by variant (%)",
        labels={"ctr": "CTR (%)", "variant": "Variant"},
    )
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("Raw numbers")
    st.dataframe(summary)

# Basic significance check (chi-squared test of independence)
if len(summary) == 2 and (summary["impressions"] > 0).all():
    contingency = [
        [summary.loc[v, "clicks"], summary.loc[v, "impressions"] - summary.loc[v, "clicks"]]
        for v in summary.index
    ]
    chi2, p_value, _, _ = chi2_contingency(contingency)

    st.subheader("Statistical significance")
    st.write(f"Chi-squared p-value: **{p_value:.4f}**")
    if p_value < 0.05:
        winner = summary["ctr"].idxmax()
        st.success(f"Result is statistically significant (p < 0.05). "
                   f"'{winner}' has the higher CTR.")
    else:
        st.warning("Not statistically significant yet — keep collecting data "
                   "before declaring a winner.")
