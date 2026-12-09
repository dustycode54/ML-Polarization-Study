"""Home page: interactive Pennsylvania county map (step 10.2).

Registered as the default page by ``app/streamlit_app.py``.
"""

import plotly.express as px
import streamlit as st

from common import (
    CLUSTER_COLORS, MARGIN_SCALE, OUTLIER_COLORS, PARTY, PARTY_NAME, fmt_margin,
    load_geojson, load_results, year_select,
)

st.title("Pennsylvania County Political Polarization")
st.markdown(
    "Pennsylvania is a swing state, but most of its 67 counties are not close. "
    "This app shows how well **demographic and economic features alone** (no past "
    "vote history) predict each county's presidential winner, groups counties into "
    "data-driven *types*, and flags the counties that vote differently from what "
    "their profile predicts. Use the sidebar to explore each part."
)

res = load_results()
geo = load_geojson()

# Filters in one row above the map.
c1, c2 = st.columns([3, 2])
with c1:
    layers = {
        "Actual winner": "actual_winner",
        "Predicted winner": "pred_winner",
        "Margin (R − D)": "margin",
        "Model P(Republican)": "p_rep",
        "County type (cluster)": "cluster_name",
        "Outlier flag": "outlier_label",
    }
    layer = st.selectbox("Color the map by", list(layers))
with c2:
    year = year_select()

df = res[res["year"] == year].copy()
df["margin_text"] = df["margin"].map(fmt_margin)
df["wrong"] = df["actual_winner"] != df["pred_winner"]
col = layers[layer]

common = dict(
    geojson=geo, locations="fips", featureidkey="id", hover_name="county",
    hover_data={"fips": False, "margin_text": True, "actual_winner": True, "pred_winner": True,
                "p_rep": ":.2f", "cluster_name": True, "outlier_reason": True},
    labels={"margin_text": "Margin", "actual_winner": "Actual", "pred_winner": "Predicted",
            "p_rep": "P(R)", "cluster_name": "Type", "outlier_reason": "Outlier reason",
            "margin": "Margin", "outlier_label": "Outlier"},
)
if col in ("actual_winner", "pred_winner"):
    fig = px.choropleth(df, color=col, color_discrete_map=PARTY,
                        category_orders={col: ["R", "D"]}, **common)
elif col == "margin":
    lim = max(60, df["margin"].abs().max())
    fig = px.choropleth(df, color="margin", color_continuous_scale=MARGIN_SCALE,
                        range_color=(-lim, lim), **common)
    fig.update_coloraxes(colorbar=dict(title="R − D<br>(points)", ticksuffix=""))
elif col == "p_rep":
    fig = px.choropleth(df, color="p_rep", color_continuous_scale=MARGIN_SCALE,
                        range_color=(0, 1), **common)
    fig.update_coloraxes(colorbar=dict(title="P(R)"))
elif col == "cluster_name":
    fig = px.choropleth(df, color=col, color_discrete_map=CLUSTER_COLORS,
                        category_orders={col: list(CLUSTER_COLORS)}, **common)
else:
    fig = px.choropleth(df, color=col, color_discrete_map=OUTLIER_COLORS,
                        category_orders={col: list(OUTLIER_COLORS)}, **common)

fig.update_geos(fitbounds="locations", visible=False)
fig.update_traces(marker_line_color="white", marker_line_width=0.6)
fig.update_layout(height=520, margin=dict(l=0, r=0, t=10, b=0),
                  legend=dict(title=None, orientation="h", y=-0.02, x=0.5, xanchor="center"))

event = st.plotly_chart(fig, on_select="rerun", selection_mode="points", key="map")
st.caption("Hover a county for details. Click one to open it on the County Profile and What-If pages. "
           "*Predicted* is the out-of-fold prediction: each county was scored by a model that never saw it.")

# Remember a clicked county for the other pages.
points = (event or {}).get("selection", {}).get("points", []) if event else []
if points:
    fips = points[0].get("location")
    if fips:
        st.session_state["fips"] = fips
        name = df.loc[df["fips"] == fips, "county"].iloc[0]
        b1, b2 = st.columns(2)
        b1.page_link("pages/1_County_Profile.py", label=f"Open {name} profile →", icon="📍")
        b2.page_link("pages/2_What_If.py", label=f"Try what-if on {name} →", icon="🎛️")

# Headline numbers for the selected year.
n_r = int((df["actual_winner"] == "R").sum())
acc = 1 - df["wrong"].mean()
rep, dem = df["rep_votes"].sum(), df["dem_votes"].sum()
statewide = (rep - dem) / (rep + dem) * 100
m1, m2, m3, m4 = st.columns(4)
m1.metric("Counties won by R / D", f"{n_r} / {len(df) - n_r}")
m2.metric("Statewide margin", fmt_margin(statewide), help="Two-party margin of all PA votes: R% − D%.")
m3.metric("Model accuracy (out-of-fold)", f"{acc:.0%}", help="Share of counties whose winner the model predicted correctly.")
m4.metric("Outlier counties", int(df["is_outlier"].sum()))

misses = df[df["wrong"]].sort_values("p_rep")
if len(misses):
    with st.expander(f"{len(misses)} counties the model got wrong in {year}"):
        st.dataframe(
            misses[["county", "actual_winner", "pred_winner", "p_rep", "margin_text", "cluster_name"]],
            hide_index=True,
            column_config={
                "county": "County", "actual_winner": "Actual", "pred_winner": "Predicted",
                "p_rep": st.column_config.NumberColumn("P(R)", format="%.2f"),
                "margin_text": "Margin", "cluster_name": "Type",
            },
        )

st.divider()
st.markdown(
    "**Pages** · **County Profile**: one county's features, prediction and explanation · "
    "**What-If Predictor**: change a county's features and watch the prediction update · "
    "**County Types**: the three clusters and how three clustering methods compare · "
    "**Over Time**: margins and polarization 2008–2024 · "
    "**Model Comparison**: all classifiers side by side · **About & Method**: data, method and limitations."
)
st.caption(f"{PARTY_NAME['R']} = red, {PARTY_NAME['D']} = blue. Margins are two-party: R% − D% of the R + D vote.")
