"""What-if predictor (step 10.4, the inference requirement).

Start from a real county's features, move sliders, and the saved classifier
(``models/classifier.joblib``) re-predicts P(Republican) on every change.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import (
    MODEL_FEATURES, PARTY, contribution_chart, county_select, explain, feature_label,
    load_classifier, load_dataset, page_header, year_select,
)

page_header(
    "What-If Predictor",
    "Pick a county, change its features, and watch the classifier's prediction update. "
    "This shows what the model learned, not what would cause a county to change its vote.",
)

ds = load_dataset()
clf = load_classifier()

c1, c2 = st.columns([2, 3])
with c1:
    fips, name = county_select()
with c2:
    year = year_select(label="Start from features in")

base_row = ds[(ds["fips"] == fips) & (ds["year"] == year)].iloc[0]

# The six features with the largest standardized coefficients get sliders up
# front; the rest sit in an expander.
coef = pd.Series(clf[-1].coef_[0], index=MODEL_FEATURES)
ranked = coef.abs().sort_values(ascending=False).index.tolist()
TOP, REST = ranked[:6], ranked[6:]


def to_natural(f: str, v: float) -> float:
    return float(np.exp(v)) if f.startswith("log_") else float(v)


def to_model(f: str, v: float) -> float:
    return float(np.log(v)) if f.startswith("log_") else float(v)


def slider_spec(f: str) -> dict:
    """Range covering every observed value with some headroom, in natural units."""
    vals = ds[f].map(lambda v: to_natural(f, v))
    if f == "rucc":
        return dict(min_value=1, max_value=9, step=1)
    lo, hi = float(vals.min()), float(vals.max())
    pad = (hi - lo) * 0.15
    lo, hi = lo - pad, hi + pad
    if f.startswith("pct_") or f in ("unemployment_rate",):
        lo, hi = max(lo, 0.0), min(hi, 100.0)
    if f.startswith("log_"):
        lo = max(lo, 1.0)
        step = 100.0 if f == "log_income" else 1.0
        return dict(min_value=float(np.floor(lo / step) * step), max_value=float(np.ceil(hi / step) * step), step=step)
    return dict(min_value=round(lo, 1), max_value=round(hi, 1), step=0.1)


prefix = f"wi-{fips}-{year}-"


def reset() -> None:
    for k in [k for k in st.session_state if str(k).startswith(prefix)]:
        del st.session_state[k]


def slider(f: str) -> float:
    spec = slider_spec(f)
    start = to_natural(f, base_row[f])
    if f == "rucc":
        start = int(round(start))
    else:
        step = spec["step"]
        start = min(max(round(round(start / step) * step, 1), spec["min_value"]), spec["max_value"])
    fmt = "%d" if f == "rucc" else ("$%.0f" if f == "log_income" else "%.1f")
    v = st.slider(feature_label(f), value=start, format=fmt, key=prefix + f,
                  help=f"{name} {year}: {to_natural(f, base_row[f]):,.1f}", **spec)
    # An untouched slider returns the exact value, not the rounded one, so the
    # starting prediction matches the county's real features.
    return float(base_row[f]) if v == start else to_model(f, v)


left, right = st.columns([1, 1], gap="large")
with left:
    st.subheader("Adjust features")
    values = {f: slider(f) for f in TOP}
    with st.expander(f"All other features ({len(REST)})"):
        values.update({f: slider(f) for f in REST})
    st.button("Reset to actual values", on_click=reset, icon=":material/restart_alt:")

base_X = base_row[MODEL_FEATURES].to_frame().T.astype(float)
new_X = pd.DataFrame([values])[MODEL_FEATURES].astype(float)
p_base, _, _ = explain(base_X)
p_new, contrib, base_value = explain(new_X)

with right:
    st.subheader("Prediction")
    winner = "R" if p_new >= 0.5 else "D"
    m1, m2 = st.columns(2)
    moved = abs(p_new - p_base) >= 0.005
    m1.metric("P(Republican win)", f"{p_new:.2f}",
              delta=f"{p_new - p_base:+.2f} vs actual features" if moved else None, delta_color="off")
    m2.metric("Predicted winner", "Republican" if winner == "R" else "Democratic")

    # Probability bar with the 0.5 decision threshold.
    fig = go.Figure()
    fig.add_trace(go.Bar(x=[p_new], y=[""], orientation="h", marker=dict(color=PARTY[winner], cornerradius=4),
                         hovertemplate="P(R) = %{x:.2f}<extra></extra>", width=0.5))
    fig.add_vline(x=0.5, line_dash="dot", line_color="#888888",
                  annotation_text="threshold 0.5", annotation_position="top right")
    fig.add_vline(x=p_base, line_width=2, line_color="#333333",
                  annotation_text=f"{name} as is: {p_base:.2f}", annotation_position="top left" if p_base > 0.5 else "top right")
    fig.update_layout(height=160, margin=dict(l=10, r=10, t=40, b=30), showlegend=False,
                      xaxis=dict(range=[0, 1], tickformat=".1f", gridcolor="rgba(128,128,128,0.2)"))
    st.plotly_chart(fig, config={"displayModeBar": False})

    st.plotly_chart(contribution_chart(contrib, "What drives this prediction (live SHAP)"))
    st.caption(f"Bars are this input's SHAP values in log-odds of R; they add to the base value "
               f"{base_value:+.2f} to give log-odds {base_value + contrib.sum():+.2f}.")

changed = [f for f in MODEL_FEATURES if not np.isclose(values[f], base_row[f], atol=1e-6)]
if changed:
    st.markdown("**Your changes:** " + " · ".join(
        f"{feature_label(f)}: {to_natural(f, base_row[f]):,.1f} → {to_natural(f, values[f]):,.1f}" for f in changed))

st.info(
    "The model predicts from **correlations across counties**, not causes. Raising one slider "
    "while holding the others fixed creates a county that may not exist (for example, high "
    "education with no change in income or density). The baseline here is the final model on "
    "this county's real features, which can differ slightly from the out-of-fold P(R) on the "
    "profile page.", icon="ℹ️",
)
