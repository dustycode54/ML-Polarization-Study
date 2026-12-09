"""County profile (step 10.3): features vs the state median, actual vs
predicted result, cluster, outlier flag and the SHAP explanation."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import (
    MODEL_FEATURES, PARTY, contribution_chart, county_select, feature_label, fmt_margin,
    load_csv, load_dataset, load_metrics, load_results, load_shap, page_header, year_select,
)

page_header("County Profile", "One county's features, election result, model prediction and the features that drove it.")

c1, c2 = st.columns([2, 3])
with c1:
    fips, name = county_select()
with c2:
    year = year_select()

ds = load_dataset()
res = load_results()
row = res[(res["fips"] == fips) & (res["year"] == year)].iloc[0]
feat_year = ds[ds["year"] == year]
county_feat = feat_year[feat_year["fips"] == fips].iloc[0]

# --- Result vs prediction ---------------------------------------------------
correct = row["actual_winner"] == row["pred_winner"]
m1, m2, m3, m4 = st.columns([1, 1, 1, 1.6])
m1.metric("Actual result", fmt_margin(row["margin"]))
m2.metric("Predicted winner", row["pred_winner"], delta="correct" if correct else "miss",
          delta_color="normal" if correct else "inverse", delta_arrow="off")
m3.metric("Model P(Republican)", f"{row['p_rep']:.2f}",
          help="Out-of-fold: predicted by a model trained without this county.")
m4.metric("County type", row["cluster_name"])

if row["is_outlier"] == 1:
    st.warning(f"**Outlier in {year}:** {row['outlier_reason']}", icon="⚠️")

persistent = load_csv("outliers/persistent_outliers.csv")
pers = persistent[persistent["fips"] == fips]
if len(pers):
    p = pers.iloc[0]
    st.info(f"**Persistent outlier ({p['outlier_type']}, flagged in {p['years_flagged']} of 5 elections).** "
            f"{p['explanation']}", icon="🔎")

left, right = st.columns([1, 1], gap="large")

# --- SHAP explanation -------------------------------------------------------
with left:
    shap = load_shap()
    srow = shap[(shap["fips"] == fips) & (shap["year"] == year)][MODEL_FEATURES].iloc[0]
    base = load_metrics()["shap"]["base_value"]
    lean = "R" if base + srow.sum() > 0 else "D"
    st.plotly_chart(contribution_chart(srow, f"Why the final model leans {lean}: top 10 features"))
    st.caption(
        f"SHAP values for the final logistic regression, in log-odds of a Republican win. "
        f"Red bars push toward R, blue toward D. The average county starts at {base:+.2f}; "
        f"this county's bars add up to {srow.sum():+.2f}. These explain the final model "
        "(trained on all counties), so they can lean slightly differently from the out-of-fold P(R) above."
    )

# --- Margin history ---------------------------------------------------------
with right:
    hist = res[res["fips"] == fips].sort_values("year")
    fig = go.Figure()
    fig.add_hline(y=0, line_width=1, line_color="#888888")
    fig.add_trace(go.Scatter(
        x=hist["year"], y=hist["margin"], mode="lines+markers", line=dict(width=2, color="#555555"),
        marker=dict(size=10, color=[PARTY[w] for w in hist["actual_winner"]], line=dict(width=2, color="white")),
        customdata=hist["margin"].map(fmt_margin), hovertemplate="%{x}: %{customdata}<extra></extra>",
    ))
    fig.update_layout(title=dict(text=f"{name} margin 2008–2024", font=dict(size=15)), height=380,
                      margin=dict(l=10, r=10, t=50, b=30), showlegend=False,
                      xaxis=dict(tickvals=hist["year"], gridcolor="rgba(0,0,0,0)"),
                      yaxis=dict(title="R − D (points)", gridcolor="rgba(128,128,128,0.2)", zeroline=False))
    st.plotly_chart(fig)

# --- Features vs state median ----------------------------------------------
st.subheader(f"Features compared with the state median ({year})")


def natural(frame: pd.DataFrame, feature: str) -> pd.Series:
    """A feature in the units people read (undo the log transform)."""
    return np.exp(frame[feature]) if feature.startswith("log_") else frame[feature]


rows = []
for f in MODEL_FEATURES:
    col = natural(feat_year, f)
    value = float(np.exp(county_feat[f]) if f.startswith("log_") else county_feat[f])
    rows.append({
        "Feature": feature_label(f),
        name: value,
        "State median": float(col.median()),
        "Percentile among 67 counties": float((col < value).mean() * 100 + (col == value).mean() * 50),
        "Pushes toward": "R" if srow[f] > 0 else "D",
        "SHAP": float(srow[f]),
    })
table = pd.DataFrame(rows).sort_values("SHAP", key=abs, ascending=False)
st.dataframe(
    table, hide_index=True, height=35 * (len(table) + 1) + 3,
    column_config={
        name: st.column_config.NumberColumn(format="%.1f"),
        "State median": st.column_config.NumberColumn(format="%.1f"),
        "Percentile among 67 counties": st.column_config.ProgressColumn(format="%.0f", min_value=0, max_value=100),
        "SHAP": st.column_config.NumberColumn("SHAP (log-odds)", format="%+.2f"),
    },
)
st.caption("Sorted by how much each feature moved this county's prediction. Density and income are shown in "
           "natural units; the model uses their logarithms.")
