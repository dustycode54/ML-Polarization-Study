"""Over time (step 10.6): county margins 2008-2024, the statewide polarization
trend, flipped counties and cluster migration (Phase 7 outputs)."""

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from common import (
    MARGIN_SCALE, SERIES_COLORS, county_options, feature_label, fmt_margin, load_csv, load_geojson, page_header,
)

page_header("Change Over Time, 2008–2024", "How county margins moved across five presidential elections, and whether Pennsylvania's counties grew more polarized.")

margins = load_csv("temporal/county_margins.csv")
GRID = "rgba(128,128,128,0.2)"

# --- Selected counties ------------------------------------------------------
st.subheader("County margins")
names = county_options()["county"].tolist()
current = st.session_state.get("fips")
start = margins.loc[margins["fips"] == current, "county"].iloc[0] if current in set(margins["fips"]) else "Luzerne"
picked = st.multiselect("Counties (up to 8)", names, default=sorted({start, "Philadelphia", "Chester", "Erie"}),
                        max_selections=8)

fig = go.Figure()
fig.add_hline(y=0, line_width=1, line_color="#888888")
statewide = margins.groupby("year").apply(
    lambda g: g["margin"].median(), include_groups=False).reset_index(name="median")
fig.add_trace(go.Scatter(x=statewide["year"], y=statewide["median"], name="Median county", mode="lines",
                         line=dict(width=2, dash="dot", color="#888888"),
                         hovertemplate="Median county %{x}: %{y:+.1f}<extra></extra>"))
for i, name in enumerate(picked):
    d = margins[margins["county"] == name].sort_values("year")
    fig.add_trace(go.Scatter(
        x=d["year"], y=d["margin"], name=name, mode="lines+markers+text", line=dict(width=2, color=SERIES_COLORS[i]),
        marker=dict(size=8, line=dict(width=2, color="white")),
        text=[name if y == d["year"].max() else "" for y in d["year"]], textposition="middle right",
        customdata=d["margin"].map(fmt_margin), hovertemplate=f"{name} %{{x}}: %{{customdata}}<extra></extra>",
    ))
fig.update_layout(height=460, margin=dict(l=10, r=120, t=10, b=30), hovermode="x unified",
                  legend=dict(orientation="h", y=1.08, x=0),
                  xaxis=dict(tickvals=sorted(margins["year"].unique()), gridcolor="rgba(0,0,0,0)"),
                  yaxis=dict(title="R − D margin (points)  ·  above 0 = Republican", gridcolor=GRID, zeroline=False))
st.plotly_chart(fig)

# --- Statewide trend --------------------------------------------------------
st.subheader("Is Pennsylvania polarizing?")
trend = load_csv("temporal/polarization_trend.csv")
first, last = trend.iloc[0], trend.iloc[-1]
m1, m2, m3 = st.columns(3)
m1.metric("Spread of county margins (std. dev.)", f"{last['county_margin_std']:.1f} pts",
          delta=f"{last['county_margin_std'] - first['county_margin_std']:+.1f} since 2008", delta_color="off",
          chart_data=trend["county_margin_std"].round(1).tolist(), border=True)
m2.metric("Landslide counties (|margin| > 20)", int(last["landslide_count"]),
          delta=f"{int(last['landslide_count'] - first['landslide_count']):+d} since 2008", delta_color="off",
          chart_data=trend["landslide_count"].tolist(), chart_type="bar", border=True)
m3.metric("Mean |margin|", f"{last['mean_absolute_margin']:.1f} pts",
          delta=f"{last['mean_absolute_margin'] - first['mean_absolute_margin']:+.1f} since 2008", delta_color="off",
          chart_data=trend["mean_absolute_margin"].round(1).tolist(), border=True)
st.caption("One measure per tile, sparkline 2008 → 2024. All three rose sharply from 2008 to 2016 and have stayed "
           f"near that level since: {int(last['landslide_count'])} of 67 counties were landslides in {int(last['year'])}.")
with st.expander("Trend table"):
    st.dataframe(trend, hide_index=True, column_config={
        "year": st.column_config.NumberColumn("Year", format="%d"),
        "county_margin_std": st.column_config.NumberColumn("Std. dev. of margins", format="%.1f"),
        "landslide_count": "Landslide counties",
        "mean_absolute_margin": st.column_config.NumberColumn("Mean |margin|", format="%.1f"),
    })

# --- Total shift map + flips ------------------------------------------------
left, right = st.columns([3, 2], gap="large")
county_level = margins.sort_values("year").groupby("fips").last().reset_index()
with left:
    st.markdown("**Total shift 2008 → 2024** (positive = moved toward R)")
    county_level["shift_text"] = county_level["total_shift"].map(lambda s: f"{s:+.1f} pts")
    lim = county_level["total_shift"].abs().max()
    fig = px.choropleth(county_level, geojson=load_geojson(), locations="fips", featureidkey="id",
                        color="total_shift", color_continuous_scale=MARGIN_SCALE, range_color=(-lim, lim),
                        hover_name="county", hover_data={"fips": False, "total_shift": False, "shift_text": True},
                        labels={"shift_text": "Shift"})
    fig.update_geos(fitbounds="locations", visible=False)
    fig.update_traces(marker_line_color="white", marker_line_width=0.6)
    fig.update_layout(height=380, margin=dict(l=0, r=0, t=0, b=0), coloraxis_colorbar=dict(title="Shift"))
    st.plotly_chart(fig)
with right:
    flips = county_level[county_level["ever_flipped"] == 1][["county", "flip_years", "total_shift"]].copy()
    flips["flip_years"] = flips["flip_years"].astype(str).str.replace(";", ", ")
    st.markdown(f"**{len(flips)} counties flipped at least once**")
    st.dataframe(flips.sort_values("total_shift", ascending=False), hide_index=True, height=35 * (len(flips) + 1) + 3, column_config={
        "county": "County", "flip_years": "Flip year(s)",
        "total_shift": st.column_config.NumberColumn("Shift 2008→24", format="%+.1f"),
    })

# --- Cluster migration + shift drivers --------------------------------------
a, b = st.columns(2, gap="large")
with a:
    st.markdown("**Did counties change type?** 2008 type (rows) vs 2024 type (columns)")
    st.dataframe(load_csv("temporal/cluster_transitions.csv"), hide_index=True)
    st.caption("Most counties keep their type; only four move between types over 16 years.")
with b:
    st.markdown("**What predicts the 2008 → 2024 shift?** Correlation with 2008 features")
    corr = load_csv("temporal/shift_correlations.csv").head(8)
    corr["feature"] = corr["feature"].map(feature_label)
    st.dataframe(corr[["feature", "pearson_r"]], hide_index=True, column_config={
        "feature": "2008 feature",
        "pearson_r": st.column_config.NumberColumn("Pearson r with shift toward R", format="%+.2f"),
    })
    st.caption("Counties with fewer college graduates and lower incomes in 2008 moved most toward R. Descriptive only.")

