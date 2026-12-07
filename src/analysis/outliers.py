"""Phase 9: outlier analysis.

A county-year is an **outlier** if at least one of five independent signals
flags it. Two signals come from the classifier, three from the clustering:

* **Model-based** (9.1), using the *out-of-fold* ``p_rep`` in
  ``county_results.csv`` (Phase 5), so a county is never scored by a model
  that saw its own result:

  - ``confident_miss``: the model was wrong and confident
    (``p_rep`` > 0.8 for a D county, or < 0.2 for an R county).
  - ``high_residual``: top 5% of ``|actual - p_rep|`` (actual = 1 for R).
    This adds misses near the 0.8 / 0.2 cut-off.

* **Cluster-based** (9.2), using the Phase 4 K-means types and Phase 8 DBSCAN:

  - ``cluster_vote``: the county voted against the majority of its K-means
    cluster *in that election* (Urban & metro core: D majority every year;
    the other two: R majority every year). The clusters are built from
    demographics only, so this flags counties whose vote does not match
    counties that look like them.
  - ``far_centroid``: top 5% of distance to the county's own K-means
    centroid (5-PC space, every county-year pooled). An unusual *profile*,
    whatever the vote.
  - ``dbscan_noise``: DBSCAN (Phase 8) labelled the county-year noise. A
    second, density-based view of an unusual profile.

* **Merge** (9.3): ``is_outlier`` = any signal (0/1); ``outlier_reason`` lists
  the signals in plain words, for the app.

* **Persistent outliers** (9.4): counties flagged in at least
  ``PERSISTENT_MIN_YEARS`` (3) of the 5 elections. Each gets its mean SHAP
  values (top features pushing towards D and towards R) and a short written
  explanation in ``EXPLANATIONS`` (report section 6). ``shap_values.csv``
  explains the final LR refit on all data, while ``p_rep`` is out-of-fold;
  for a linear model on 335 rows the two agree closely, and SHAP is only used
  to say *which features* drive the prediction.

The outlier *type* summarises which signals fired:

* **model miss**: model-based flags in at least 2 elections (the vote differs
  from what demographics predict),
* **cluster misfit**: mostly ``cluster_vote`` (the model usually gets it right;
  the county votes unlike the rest of its cluster),
* **extreme profile**: mostly distance/noise flags (an unusual county, usually
  predicted correctly).

Outputs (``python -m src.analysis.outliers``):

* ``outputs/county_results.csv``: ``is_outlier``, ``outlier_reason``.
* ``outputs/outliers/outlier_flags.csv``: one row per county-year with every
  flag, ``residual``, ``centroid_distance`` and ``n_flags``.
* ``outputs/outliers/persistent_outliers.csv``: one row per persistent county.
* Figures: ``outputs/figures/outlier_pca.png``, ``outlier_shap.png``.
"""

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis.cluster import CLUSTER_NAMES, PIPELINE_FILE
from src.analysis.cluster_compare import METHODS_FILE
from src.analysis.results import read_county_results, update_county_results
from src.config import ELECTION_YEARS, FIGURES_DIR, OUTPUTS_DIR
from src.features.preprocess import MODEL_FEATURES, load_modeling_data
from src.models.interpret import SHAP_FILE

OUTLIER_DIR = OUTPUTS_DIR / "outliers"
FLAGS_FILE = OUTLIER_DIR / "outlier_flags.csv"
PERSISTENT_FILE = OUTLIER_DIR / "persistent_outliers.csv"
PCA_FIGURE = FIGURES_DIR / "outlier_pca.png"
SHAP_FIGURE = FIGURES_DIR / "outlier_shap.png"

CONFIDENT = 0.8              # p_rep > 0.8 or < 1 - 0.8 counts as confident
RESIDUAL_QUANTILE = 0.95     # top 5% of |actual - p_rep|
DISTANCE_QUANTILE = 0.95     # top 5% of distance to own centroid
PERSISTENT_MIN_YEARS = 3     # flagged in >= 3 of 5 elections

MODEL_FLAGS = ["confident_miss", "high_residual"]
CLUSTER_FLAGS = ["cluster_vote", "far_centroid", "dbscan_noise"]
FLAGS = MODEL_FLAGS + CLUSTER_FLAGS
OUTLIER_TYPES = ["model miss", "cluster misfit", "extreme profile"]

# Step 9.4: qualitative explanations for the persistent outliers. Each draws on
# the county's SHAP drivers (persistent_outliers.csv) and its margins; the
# outside context (universities, prisons, commuter flows) is ours and is not
# in the features. Needs B's review before it goes in the report.
EXPLANATIONS = {
    "Cumberland": (
        "The model's largest persistent miss: p(R) is about 0.05 in every election, yet the county "
        "votes R by 10-19 points. Its features (40% bachelor's, 7.5% foreign-born, almost no farming "
        "or mining) look like the Democratic collar suburbs, but this Harrisburg West Shore suburb has "
        "a Republican tradition the demographic features cannot see; its margin is narrowing (R+19 in "
        "2016, R+10 in 2024)."
    ),
    "Luzerne": (
        "A 2016 flip (D+5 in 2012 to R+20), held since. Density, a large Hispanic population "
        "(Hazleton) and foreign-born share keep p(R) at 0.1-0.25, the profile of a Democratic urban "
        "county. The shift came from the older white working-class electorate of a former coal and "
        "union region, a realignment that the slowly changing demographics do not register."
    ),
    "Berks": (
        "R since 2012 although the model says D (p(R) about 0.2), driven by Reading's large Hispanic "
        "(25%) and foreign-born population. The county average mixes a heavily Latino, Democratic city "
        "with a conservative rural and exurban hinterland: a clear case of the ecological fallacy "
        "behind county-level features."
    ),
    "Lackawanna": (
        "D every year, but the margin fell from D+28 (2012) to D+3 (2024), and in 2024 the model gave "
        "it p(R) = 0.81 (a confident miss). Scranton's union and Catholic Democratic tradition held the "
        "county even as its demographics moved towards those of neighbouring Republican counties. In "
        "2008 and 2012 it also sat in the mostly-R Suburban & exurban cluster while voting D."
    ),
    "Northampton": (
        "A Lehigh Valley bellwether: D in 2008, 2012 and 2020, R in 2016 and 2024, never by more than "
        "12 points. Its education and foreign-born share point to D (p(R) about 0.2) while its "
        "Suburban & exurban cluster is mostly R, so it is flagged whichever way it votes: a near "
        "50/50 county that no single label fits."
    ),
    "Bucks": (
        "The closest of the Philadelphia collar counties (margins within 9 points; R by a hair in "
        "2024). The model predicts D every year (education, foreign-born share, no farming), and its "
        "Suburban & exurban cluster is mostly R, so it is flagged as a cluster misfit while D and as a "
        "model miss when it voted R."
    ),
    "Chester": (
        "PA's most educated county (57% bachelor's), which the model rightly predicts D, even in 2012, "
        "when Romney carried it by a fraction of a point (the one confident miss). It is an outlier "
        "mainly relative to its cluster: the K-means types are built on urbanicity and distress, not "
        "education, so the affluent collar suburbs share a type with Republican exurbs like York and Adams."
    ),
    "Montgomery": (
        "A cluster misfit, not a model miss: it votes D by 14-27 points and the model agrees "
        "(p(R) about 0.02). Highly educated (53% bachelor's) and 11% foreign-born, it shares the "
        "Suburban & exurban type with mostly Republican counties because the clusters separate "
        "counties by urbanicity, not by education."
    ),
    "Philadelphia": (
        "An extreme profile, not an extreme vote for its features: the densest county, 38% Black and "
        "15% foreign-born, it is the farthest county from any centroid and DBSCAN noise in all five "
        "years. The model predicts its D landslides correctly (p(R) near 0)."
    ),
    "Centre": (
        "Home of Penn State: the youngest county (median age 34) with 46% bachelor's and many renters, "
        "so it is far from every other county in feature space (DBSCAN noise in 4 of 5 years). The "
        "model predicts D correctly, but the margins are close (D+0 to D+12) because the university "
        "town is surrounded by Republican rural townships."
    ),
    "Cameron": (
        "PA's smallest county (about 4,500 people), the oldest (median age 53) and the most "
        "manufacturing-dependent (31% of workers). That mix puts it far from its centroid in every "
        "election, but it votes like the rest of rural PA and the model predicts R correctly."
    ),
    "Forest": (
        "A tiny, sparsely populated county whose 14% Black share comes mostly from a state prison "
        "(SCI Forest) counted in the Census population; this pulls its profile away from every "
        "cluster. Its vote is ordinary rural R and is predicted correctly. A data-quality lesson: "
        "group-quarters populations distort per-capita features for small counties."
    ),
    "Monroe": (
        "A Pocono county of New York and New Jersey commuters: owner-occupied housing like an exurb, "
        "but 13% Black, 18% Hispanic and 11% foreign-born. That unusual mix makes it DBSCAN noise and "
        "one of the counties K-means and Ward disagree on (Phase 8). D until 2020, it voted R by one "
        "point in 2024, which the model only half expected (p(R) = 0.67)."
    ),
}

FLAG_COLORS = {"model miss": "#d62728", "cluster misfit": "#ff7f00", "extreme profile": "#6a3d9a"}


# --- inputs -----------------------------------------------------------------

def load_inputs() -> pd.DataFrame:
    """``county_results.csv`` joined with the features, DBSCAN noise and centroid distance."""
    res = read_county_results()
    if res["p_rep"].isna().any() or res["cluster"].isna().any():
        raise RuntimeError("run Phases 4 and 5 first (county_results.csv needs p_rep and cluster)")
    df = load_modeling_data()[3]
    methods = pd.read_csv(METHODS_FILE, dtype={"fips": str})[["fips", "year", "dbscan_noise"]]
    keep = ["fips", "county", "year", "actual_winner", "pred_winner", "p_rep", "cluster", "cluster_name"]
    out = (res[keep]
           .merge(df.drop(columns=["county"]), on=["fips", "year"], how="left", validate="one_to_one")
           .merge(methods, on=["fips", "year"], how="left", validate="one_to_one"))
    pipe = joblib.load(PIPELINE_FILE)
    assert (pipe.predict(out) == out["cluster"]).all(), "county_results clusters are stale; rerun Phase 4"
    out["centroid_distance"] = centroid_distance(pipe, out)
    return out


def centroid_distance(pipe, df: pd.DataFrame) -> np.ndarray:
    """Distance from each row to its own K-means centroid, in PC space."""
    d = np.asarray(pipe.transform(df))
    return d[np.arange(len(df)), pipe.predict(df)]


# --- 9.1 model-based --------------------------------------------------------

def model_flags(df: pd.DataFrame, confident: float = CONFIDENT,
                quantile: float = RESIDUAL_QUANTILE) -> pd.DataFrame:
    actual = (df["actual_winner"] == "R").astype(int)
    residual = (actual - df["p_rep"]).abs()
    wrong = df["actual_winner"] != df["pred_winner"]
    sure = (df["p_rep"] > confident) | (df["p_rep"] < 1 - confident)
    return pd.DataFrame({
        "residual": residual,
        "confident_miss": wrong & sure,
        "high_residual": residual >= residual.quantile(quantile),
    }, index=df.index)


# --- 9.2 cluster-based ------------------------------------------------------

def cluster_majority(df: pd.DataFrame) -> pd.Series:
    """Majority winner of each row's K-means cluster in that election (NA on a tie)."""
    share_r = (df["actual_winner"] == "R").groupby([df["year"], df["cluster"]]).transform("mean")
    return pd.Series(np.select([share_r > 0.5, share_r < 0.5], ["R", "D"], default=""),
                     index=df.index).replace("", pd.NA)


def cluster_flags(df: pd.DataFrame, quantile: float = DISTANCE_QUANTILE) -> pd.DataFrame:
    majority = cluster_majority(df)
    dist = df["centroid_distance"]
    return pd.DataFrame({
        "cluster_majority": majority,
        "cluster_vote": (majority.notna() & (df["actual_winner"] != majority)).astype(bool),
        "far_centroid": dist >= dist.quantile(quantile),
        "dbscan_noise": df["dbscan_noise"] == 1,
    }, index=df.index)


# --- 9.3 merge --------------------------------------------------------------

def describe(row: pd.Series) -> str:
    """Plain-language ``outlier_reason`` for one flagged county-year."""
    parts = []
    if row["confident_miss"]:
        parts.append(f"confident miss: predicted {row['pred_winner']} with p(R) = {row['p_rep']:.2f}, "
                     f"actual {row['actual_winner']}")
    elif row["high_residual"]:
        parts.append(f"large residual: p(R) = {row['p_rep']:.2f}, actual {row['actual_winner']}")
    if row["cluster_vote"]:
        parts.append(f"voted {row['actual_winner']} unlike most of its cluster "
                     f"({row['cluster_name']}, majority {row['cluster_majority']})")
    if row["far_centroid"]:
        parts.append("unusual profile: top 5% distance from its cluster centre")
    if row["dbscan_noise"]:
        parts.append("DBSCAN noise point")
    return "; ".join(parts)


def outlier_type(flags: pd.DataFrame, min_model_years: int = 2) -> str:
    """Type of a county from its per-year flags (see module docstring).

    ``model miss`` needs model-based flags in at least ``min_model_years``
    elections, so one stray miss does not outweigh a persistent pattern.
    Otherwise the more frequent of ``cluster_vote`` and the profile flags
    (``far_centroid`` / ``dbscan_noise``) decides; a tie goes to cluster misfit.
    """
    if flags[MODEL_FLAGS].any(axis=1).sum() >= min_model_years:
        return "model miss"
    misfit = flags["cluster_vote"].sum()
    extreme = flags[["far_centroid", "dbscan_noise"]].any(axis=1).sum()
    return "cluster misfit" if misfit >= extreme and misfit > 0 else "extreme profile"


def build_flags(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Every flag for every county-year, plus ``is_outlier`` and ``outlier_reason``."""
    if df is None:
        df = load_inputs()
    new = pd.concat([model_flags(df), cluster_flags(df)], axis=1)
    out = pd.concat([df.drop(columns=new.columns, errors="ignore"), new], axis=1)
    out[FLAGS] = out[FLAGS].astype(bool)
    out["n_flags"] = out[FLAGS].sum(axis=1)
    out["is_outlier"] = (out["n_flags"] > 0).astype(int)
    out["outlier_reason"] = [describe(r) if r["is_outlier"] else "" for _, r in out.iterrows()]
    return out.sort_values(["year", "fips"]).reset_index(drop=True)


# --- 9.4 persistent outliers ------------------------------------------------

def shap_summary(fips: str, shap: pd.DataFrame, n: int = 3) -> tuple[str, str]:
    """Top ``n`` features pushing the county towards D and towards R (mean SHAP, log-odds)."""
    mean = shap.loc[shap["fips"] == fips, MODEL_FEATURES].mean().sort_values()
    fmt = lambda s: ", ".join(f"{k} ({v:+.2f})" for k, v in s.items())
    return fmt(mean[mean < 0].head(n)), fmt(mean[mean > 0].tail(n)[::-1])


def persistent_outliers(flags: pd.DataFrame, shap: pd.DataFrame | None = None,
                        min_years: int = PERSISTENT_MIN_YEARS) -> pd.DataFrame:
    """One row per county flagged in at least ``min_years`` elections."""
    if shap is None:
        shap = pd.read_csv(SHAP_FILE, dtype={"fips": str})
    rows = []
    for (fips, county), g in flags.groupby(["fips", "county"]):
        g = g.sort_values("year")
        n_years = int(g["is_outlier"].sum())
        if n_years < min_years:
            continue
        toward_d, toward_r = shap_summary(fips, shap)
        rows.append({
            "fips": fips, "county": county,
            "cluster_name_2024": g["cluster_name"].iloc[-1],
            "winners": "".join(g["actual_winner"]),
            "margins": " / ".join(f"{m:+.0f}" for m in g["margin"]),
            "p_rep": " / ".join(f"{p:.2f}" for p in g["p_rep"]),
            "years_flagged": n_years,
            **{flag: int(g[flag].sum()) for flag in FLAGS},
            "outlier_type": outlier_type(g),
            "shap_toward_d": toward_d,
            "shap_toward_r": toward_r,
            "explanation": EXPLANATIONS.get(county, ""),
        })
    out = pd.DataFrame(rows)
    out["outlier_type"] = pd.Categorical(out["outlier_type"], OUTLIER_TYPES, ordered=True)
    return (out.sort_values(["outlier_type", "years_flagged", "confident_miss", "county"],
                            ascending=[True, False, False, True]).reset_index(drop=True))


# --- figures ---------------------------------------------------------------

def plot_outliers_pca(flags: pd.DataFrame, persistent: pd.DataFrame, path=PCA_FIGURE) -> None:
    """All 335 county-years in PC1/PC2; flagged ones marked, persistent ones labelled (2024)."""
    res = read_county_results()[["fips", "year", "pc1", "pc2"]]
    f = flags.merge(res, on=["fips", "year"])
    kind = dict(zip(persistent["county"], persistent["outlier_type"]))
    fig, ax = plt.subplots(figsize=(8.5, 6))
    base = f["is_outlier"] == 0
    ax.scatter(f.loc[base, "pc1"], f.loc[base, "pc2"], s=14, color="#bbbbbb", label="not flagged")
    flagged = f[~base]
    colors = [FLAG_COLORS.get(kind.get(c), "#555555") for c in flagged["county"]]
    ax.scatter(flagged["pc1"], flagged["pc2"], s=10 + 14 * flagged["n_flags"], facecolor="none",
               edgecolor=colors, lw=1.2)
    for t, c in FLAG_COLORS.items():
        ax.scatter([], [], s=40, facecolor="none", edgecolor=c, lw=1.2, label=f"persistent: {t}")
    ax.scatter([], [], s=40, facecolor="none", edgecolor="#555555", lw=1.2, label="flagged in < 3 years")
    last = f[(f["year"] == max(ELECTION_YEARS)) & f["county"].isin(kind)]
    for r in last.itertuples():
        ax.annotate(r.county, (r.pc1, r.pc2), xytext=(4, 3), textcoords="offset points", fontsize=7.5,
                    color=FLAG_COLORS[kind[r.county]])
    ax.set(xlabel="PC1 Urbanicity", ylabel="PC2 Economic distress",
           title="Outliers among PA county-years, 2008-2024\n(marker size = number of signals; labels at 2024 position)")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_outlier_shap(persistent: pd.DataFrame, shap: pd.DataFrame | None = None,
                      n: int = 6, path=SHAP_FIGURE) -> None:
    """Mean SHAP (log-odds of R) of the top ``n`` features for each persistent outlier."""
    if shap is None:
        shap = pd.read_csv(SHAP_FILE, dtype={"fips": str})
    rows = list(persistent.itertuples())
    ncol = 4
    nrow = int(np.ceil(len(rows) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 2.6 * nrow), squeeze=False)
    for ax, r in zip(axes.flat, rows):
        mean = shap.loc[shap["fips"] == r.fips, MODEL_FEATURES].mean()
        top = mean.reindex(mean.abs().sort_values().index[-n:])
        ax.barh(top.index, top.values, color=np.where(top > 0, "#d62728", "#2166ac"))
        ax.axvline(0, color="black", lw=0.6)
        ax.set_title(f"{r.county} ({r.winners})", fontsize=9, color=FLAG_COLORS[r.outlier_type])
        ax.tick_params(labelsize=7)
    for ax in axes.flat[len(rows):]:
        ax.axis("off")
    fig.suptitle("Persistent outliers: mean SHAP per feature, 2008-2024 (log-odds of R; red = towards R)\n"
                 "title colour = outlier type: red model miss, orange cluster misfit, purple extreme profile",
                 fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


# --- driver ----------------------------------------------------------------

FLAG_COLUMNS = ["fips", "county", "year", "actual_winner", "pred_winner", "p_rep", "residual",
                "cluster", "cluster_name", "cluster_majority", "centroid_distance", *FLAGS,
                "n_flags", "is_outlier", "outlier_reason"]


def run() -> dict[str, pd.DataFrame]:
    flags = build_flags()
    shap = pd.read_csv(SHAP_FILE, dtype={"fips": str})
    persistent = persistent_outliers(flags, shap)
    return {"flags": flags, "persistent": persistent, "shap": shap}


def main() -> None:
    out = run()
    flags, persistent = out["flags"], out["persistent"]
    missing = persistent.loc[persistent["explanation"] == "", "county"].tolist()
    if missing:
        print(f"WARNING: no written explanation for persistent outliers: {', '.join(missing)}")

    update_county_results(flags[["fips", "year", "is_outlier", "outlier_reason"]])
    OUTLIER_DIR.mkdir(parents=True, exist_ok=True)
    flags[FLAG_COLUMNS].round(4).to_csv(FLAGS_FILE, index=False)
    persistent.to_csv(PERSISTENT_FILE, index=False)
    plot_outliers_pca(flags, persistent)
    plot_outlier_shap(persistent, out["shap"])

    print(f"Wrote is_outlier / outlier_reason to county_results.csv, tables to {OUTLIER_DIR}")
    print(f"Flags (county-years): " + ", ".join(f"{f} {int(flags[f].sum())}" for f in FLAGS))
    print(f"Outliers: {int(flags['is_outlier'].sum())} of {len(flags)} county-years, "
          f"{flags.loc[flags['is_outlier'] == 1, 'county'].nunique()} counties")
    cols = ["county", "winners", "years_flagged", *FLAGS, "outlier_type"]
    print(f"\nPersistent outliers (flagged in >= {PERSISTENT_MIN_YEARS} of {len(ELECTION_YEARS)} elections):")
    print(persistent[cols].to_string(index=False))


if __name__ == "__main__":
    main()
