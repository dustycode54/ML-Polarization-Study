"""Cluster explorer (step 10.5): PC1/PC2 scatter, cluster profiles and the
K-means vs hierarchical vs DBSCAN comparison (Phase 8)."""

import plotly.express as px
import streamlit as st

from common import (
    CLUSTER_COLORS, figure_path, load_csv, load_results, page_header, year_select,
)

page_header(
    "County Types (Clusters)",
    "PCA compresses the 18 features into a few components; K-means groups the 67 counties into three types. "
    "PC1 (urbanicity) runs from rural, older and white to dense, educated and diverse; "
    "PC2 (economic distress) rises with poverty and unemployment.",
)

res = load_results()
methods = load_csv("cluster_comparison/cluster_methods.csv")

c1, c2 = st.columns([3, 2])
with c1:
    method = st.segmented_control(
        "Color by", ["K-means", "Hierarchical (Ward)", "DBSCAN"], default="K-means", required=True)
with c2:
    year = year_select()

df = res[res["year"] == year].merge(
    methods[["fips", "year", "hierarchical_name", "dbscan_noise"]], on=["fips", "year"], how="left")
df["DBSCAN"] = df["dbscan_noise"].map({1: "Noise (outlier)", 0: "Main cluster"})
color_col, cmap = {
    "K-means": ("cluster_name", CLUSTER_COLORS),
    "Hierarchical (Ward)": ("hierarchical_name", CLUSTER_COLORS),
    "DBSCAN": ("DBSCAN", {"Main cluster": "#9aa5b1", "Noise (outlier)": "#e0a100"}),
}[method]
df["Winner"] = df["actual_winner"].map({"R": "Republican win", "D": "Democratic win"})

fig = px.scatter(
    df, x="pc1", y="pc2", color=color_col, symbol="Winner", color_discrete_map=cmap,
    category_orders={color_col: list(cmap), "Winner": ["Republican win", "Democratic win"]},
    symbol_map={"Republican win": "circle", "Democratic win": "diamond"},
    hover_name="county", hover_data={"pc1": ":.2f", "pc2": ":.2f", "cluster_name": True, "p_rep": ":.2f", color_col: False},
    labels={"pc1": "PC1 urbanicity →", "pc2": "PC2 economic distress →", "cluster_name": "K-means type",
            "p_rep": "P(R)", "hierarchical_name": "Ward type"},
)
fig.update_traces(marker=dict(size=11, line=dict(width=1.5, color="white")))
fig.update_layout(height=520, margin=dict(l=10, r=10, t=10, b=10),
                  legend=dict(title=None, orientation="h", y=1.08, x=0),
                  xaxis=dict(gridcolor="rgba(128,128,128,0.2)", zeroline=False),
                  yaxis=dict(gridcolor="rgba(128,128,128,0.2)", zeroline=False))
st.plotly_chart(fig)
st.caption("Each point is a county; circles voted R, diamonds voted D. Hover for the name. "
           "Other years are projected with the 2024 PCA after a within-year alignment.")

# --- Profiles ---------------------------------------------------------------
st.subheader("Cluster profiles (2024 election and features)")
prof = load_csv("cluster_profiles.csv")
show = {
    "cluster_name": "Type", "n_counties": "Counties", "r_win_rate": "R win rate",
    "mean_margin": "Mean margin", "pct_bachelors": "Bachelor's %", "pct_white_nh": "White NH %",
    "median_age": "Median age", "density_median": "Density (median)",
    "median_hh_income_2024usd": "Median income", "pct_manufacturing": "Manufacturing %",
    "pct_ag_mining": "Ag & mining %", "rucc": "RUCC (mean)",
}
st.dataframe(
    prof[list(show)].rename(columns=show), hide_index=True,
    column_config={
        "R win rate": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
        "Mean margin": st.column_config.NumberColumn(format="%+.1f"),
        "Median income": st.column_config.NumberColumn(format="$%d"),
        **{c: st.column_config.NumberColumn(format="%.1f") for c in
           ["Bachelor's %", "White NH %", "Median age", "Density (median)", "Manufacturing %", "Ag & mining %", "RUCC (mean)"]},
    },
)
with st.expander("Which counties are in each type?"):
    for _, r in prof.iterrows():
        st.markdown(f"**{r['cluster_name']}** ({r['n_counties']}): {r['counties']}")

# --- Method comparison ------------------------------------------------------
st.subheader("Do other clustering methods agree?")
scores = load_csv("cluster_comparison/method_scores.csv")
a, b = st.columns([3, 2], gap="large")
with a:
    st.dataframe(
        scores[["label", "cluster_sizes", "n_noise", "silhouette", "davies_bouldin", "ari_vs_winner", "deterministic"]],
        hide_index=True,
        column_config={
            "label": "Method", "cluster_sizes": "Cluster sizes", "n_noise": "Noise",
            "silhouette": st.column_config.NumberColumn("Silhouette ↑", format="%.3f"),
            "davies_bouldin": st.column_config.NumberColumn("Davies-Bouldin ↓", format="%.3f"),
            "ari_vs_winner": st.column_config.NumberColumn("ARI vs winner", format="%.2f"),
            "deterministic": "Deterministic",
        },
    )
    st.markdown(
        "- **K-means and Ward agree on 64 of 67 counties** (adjusted Rand index 0.87); Perry and Union move "
        "rural → suburban and Monroe urban → suburban under Ward.\n"
        "- **DBSCAN finds one cluster plus 5 noise counties** (Philadelphia, Cameron, Centre, Monroe, Pike): "
        "there is no density gap between the types.\n"
        "- **Takeaway:** the three types are robust to the method, but they summarize a rural–urban "
        "*continuum* rather than clearly separate groups."
    )
with b:
    ari = load_csv("cluster_comparison/method_ari.csv").rename(columns={"Unnamed: 0": "Method"})
    st.markdown("**Adjusted Rand index between methods**")
    st.dataframe(ari, hide_index=True, column_config={c: st.column_config.NumberColumn(format="%.2f") for c in ari.columns[1:]})
    xt = load_csv("cluster_comparison/kmeans_vs_hierarchical.csv")
    st.markdown("**K-means (rows) vs Ward (columns)**")
    st.dataframe(xt, hide_index=True)

with st.expander("Report figures: dendrogram and DBSCAN k-distance plot"):
    st.image(str(figure_path("cluster_dendrogram.png")), caption="Ward dendrogram of the 67 counties")
    st.image(str(figure_path("cluster_kdistance.png")), caption="4-distance curve used to choose DBSCAN eps = 3.0")
