"""Phase 8: clustering method comparison (K-means vs hierarchical vs DBSCAN).

All three methods see the **same space**: the 5 PC scores of the 2024 rows
produced by ``models/cluster_pipeline.joblib`` (year align -> impute + scale
-> PCA). Only the clustering step changes, so any difference between the
label sets comes from the method, not from the features.

* **Hierarchical** (8.1): agglomerative, Ward linkage, cut at the K-means
  ``K`` (3). Ward merges the pair of clusters that least increases the
  within-cluster sum of squares, which is the K-means objective, so the two
  should agree closely. Its ids are matched to the K-means ids (Hungarian
  assignment on the crosstab), so ``CLUSTER_NAMES`` apply to both.
* **DBSCAN** (8.2): ``eps`` is read off the k-distance plot and
  ``min_samples`` is tried at 3-5 (``dbscan_grid``). The chosen setting,
  ``EPS = 3.0`` with ``MIN_SAMPLES = 4``, sits at the knee of the
  4-distance curve, and at that ``eps`` the noise set is the same for every
  ``min_samples`` in 3-5. DBSCAN finds **one** dense cluster plus noise: PA
  counties form a continuum in this space, not separate dense groups.
  Noise counties are an independent outlier signal for Phase 9.
* **Comparison** (8.3): silhouette per method, pairwise adjusted Rand
  index (and ARI with the actual 2024 winner), and the K-means x
  hierarchical crosstab.

Other election years: K-means uses ``predict``. Hierarchical and DBSCAN have
no ``predict``, so an aligned county-year gets the hierarchical cluster of
the nearest 2024 county (1-NN; nearest-*centroid* would not work, because a
Ward partition is not a set of Voronoi cells: it moves Monroe and Union),
and the DBSCAN cluster of the nearest 2024 core county within ``eps``
(otherwise noise), the standard out-of-sample rule. On the 2024 rows both
reproduce the fitted labels exactly.

Outputs (``python -m src.analysis.cluster_compare``):

* ``outputs/cluster_comparison/cluster_methods.csv``: one row per
  county-year, ``fips``, ``county``, ``year``, ``kmeans``, ``hierarchical``,
  ``hierarchical_name``, ``dbscan`` (-1 = noise), ``dbscan_noise``.
* ``method_scores.csv``, ``method_ari.csv``, ``kmeans_vs_hierarchical.csv``,
  ``dbscan_grid.csv``, ``hierarchical_profiles.csv`` in the same folder.
* Figures in ``outputs/figures/``: ``cluster_dendrogram.png``,
  ``cluster_kdistance.png``, ``cluster_methods_pca.png``.
"""

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage, set_link_color_palette
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import DBSCAN, AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors

from src.analysis.cluster import CLUSTER_NAMES, K, PIPELINE_FILE, fit_year_rows, pc_scores, profile_clusters
from src.config import FIGURES_DIR, OUTPUTS_DIR, RANDOM_STATE
from src.features.preprocess import load_modeling_data

COMPARE_DIR = OUTPUTS_DIR / "cluster_comparison"
METHODS_FILE = COMPARE_DIR / "cluster_methods.csv"
SCORES_FILE = COMPARE_DIR / "method_scores.csv"
ARI_FILE = COMPARE_DIR / "method_ari.csv"
CROSSTAB_FILE = COMPARE_DIR / "kmeans_vs_hierarchical.csv"
DBSCAN_GRID_FILE = COMPARE_DIR / "dbscan_grid.csv"
HIER_PROFILES_FILE = COMPARE_DIR / "hierarchical_profiles.csv"
DENDROGRAM_FIGURE = FIGURES_DIR / "cluster_dendrogram.png"
KDISTANCE_FIGURE = FIGURES_DIR / "cluster_kdistance.png"
METHODS_FIGURE = FIGURES_DIR / "cluster_methods_pca.png"

LINKAGE = "ward"
EPS = 3.0
MIN_SAMPLES = 4
MIN_SAMPLES_RANGE = (3, 4, 5)
EPS_GRID = np.round(np.arange(1.0, 4.01, 0.25), 2)
NOISE = -1

METHODS = ["kmeans", "hierarchical", "dbscan"]
METHOD_LABELS = {"kmeans": "K-means (k = 3)", "hierarchical": "Hierarchical (Ward, k = 3)",
                 "dbscan": f"DBSCAN (eps = {EPS}, min_samples = {MIN_SAMPLES})"}
CLUSTER_COLORS = {0: "#4daf4a", 1: "#ff7f00", 2: "#377eb8", NOISE: "#d62728"}


def load_space(df: pd.DataFrame | None = None, pipe=None):
    """The full table, the fitted K-means pipeline, and 2024 rows + PC scores."""
    if df is None:
        df = load_modeling_data()[3]
    if pipe is None:
        pipe = joblib.load(PIPELINE_FILE)
    d24 = fit_year_rows(df)
    return df, pipe, d24, pc_scores(pipe, d24)


# --- 8.1 hierarchical -------------------------------------------------------

def match_labels(reference: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Relabel ``labels`` so they overlap ``reference`` as much as possible.

    Hungarian assignment on the crosstab; ids without a partner (or noise,
    -1) are left unchanged.
    """
    ids = sorted(set(labels) - {NOISE})
    refs = sorted(set(reference))
    overlap = np.array([[np.sum((labels == a) & (reference == b)) for b in refs] for a in ids])
    rows, cols = linear_sum_assignment(-overlap)
    mapping = {ids[r]: refs[c] for r, c in zip(rows, cols)}
    return np.array([mapping.get(l, l) for l in labels])


def fit_hierarchical(X: np.ndarray, k: int = K, reference: np.ndarray | None = None) -> np.ndarray:
    """Ward agglomerative labels, matched to ``reference`` ids if given."""
    labels = AgglomerativeClustering(n_clusters=k, linkage=LINKAGE).fit_predict(X)
    return labels if reference is None else match_labels(reference, labels)


def hierarchical_predict(X_fit: np.ndarray, labels: np.ndarray, X_new: np.ndarray) -> np.ndarray:
    """Out-of-sample hierarchical label: that of the nearest fitted point (1-NN)."""
    _, idx = NearestNeighbors(n_neighbors=1).fit(X_fit).kneighbors(X_new)
    return labels[idx[:, 0]]


# --- 8.2 DBSCAN -------------------------------------------------------------

def k_distances(X: np.ndarray, min_samples: int) -> np.ndarray:
    """Sorted distance from each point to its ``min_samples``-th neighbour.

    The point itself counts as the first neighbour, matching how DBSCAN
    counts ``min_samples``. A point with k-distance <= eps is a core point.
    """
    dist, _ = NearestNeighbors(n_neighbors=min_samples).fit(X).kneighbors(X)
    return np.sort(dist[:, -1])


def dbscan_grid(X: np.ndarray, counties, eps_grid=EPS_GRID, min_samples_range=MIN_SAMPLES_RANGE,
                reference: np.ndarray | None = None) -> pd.DataFrame:
    """Clusters, noise and scores for each (eps, min_samples)."""
    counties = np.asarray(counties)
    rows = []
    for m in min_samples_range:
        for eps in eps_grid:
            l = DBSCAN(eps=eps, min_samples=m).fit_predict(X)
            n_clusters = len(set(l) - {NOISE})
            noise = l == NOISE
            sil = (silhouette_score(X[~noise], l[~noise])
                   if n_clusters > 1 and (~noise).sum() > n_clusters else np.nan)
            rows.append({
                "min_samples": m, "eps": eps, "n_clusters": n_clusters, "n_noise": int(noise.sum()),
                "silhouette_non_noise": sil,
                "ari_vs_kmeans": adjusted_rand_score(reference, l) if reference is not None else np.nan,
                "noise_counties": ", ".join(sorted(counties[noise])) if noise.sum() <= 10 else "",
            })
    return pd.DataFrame(rows)


def fit_dbscan(X: np.ndarray, eps: float = EPS, min_samples: int = MIN_SAMPLES) -> DBSCAN:
    return DBSCAN(eps=eps, min_samples=min_samples).fit(X)


def dbscan_predict(db: DBSCAN, X_fit: np.ndarray, X_new: np.ndarray) -> np.ndarray:
    """Out-of-sample DBSCAN: the cluster of the nearest core point within ``eps``, else noise."""
    cores = X_fit[db.core_sample_indices_]
    core_labels = db.labels_[db.core_sample_indices_]
    if len(cores) == 0:
        return np.full(len(X_new), NOISE)
    dist, idx = NearestNeighbors(n_neighbors=1).fit(cores).kneighbors(X_new)
    return np.where(dist[:, 0] <= db.eps, core_labels[idx[:, 0]], NOISE)


# --- 8.3 comparison ---------------------------------------------------------

def method_scores(X: np.ndarray, labels: dict[str, np.ndarray], winner: np.ndarray) -> pd.DataFrame:
    """Silhouette / Davies-Bouldin per method (noise excluded), plus ARI with the winner."""
    rows = []
    for name, l in labels.items():
        noise = l == NOISE
        n_clusters = len(set(l) - {NOISE})
        ok = n_clusters > 1
        rows.append({
            "method": name, "label": METHOD_LABELS[name], "n_clusters": n_clusters,
            "n_noise": int(noise.sum()),
            "cluster_sizes": " / ".join(str(int((l == c).sum())) for c in sorted(set(l) - {NOISE})),
            "silhouette": silhouette_score(X[~noise], l[~noise]) if ok else np.nan,
            "davies_bouldin": davies_bouldin_score(X[~noise], l[~noise]) if ok else np.nan,
            "ari_vs_winner": adjusted_rand_score(winner, l),
            "deterministic": name != "kmeans",
        })
    return pd.DataFrame(rows).set_index("method")


def ari_matrix(labels: dict[str, np.ndarray]) -> pd.DataFrame:
    names = list(labels)
    return pd.DataFrame([[adjusted_rand_score(labels[a], labels[b]) for b in names] for a in names],
                        index=names, columns=names)


def kmeans_vs_hierarchical(km: np.ndarray, hc: np.ndarray) -> pd.DataFrame:
    table = pd.crosstab(pd.Series(km, name="K-means").map(CLUSTER_NAMES),
                        pd.Series(hc, name="Hierarchical (Ward)").map(CLUSTER_NAMES))
    order = [CLUSTER_NAMES[i] for i in sorted(CLUSTER_NAMES)]
    return table.reindex(index=order, columns=order, fill_value=0)


def kmeans_seed_ari(X: np.ndarray, km: np.ndarray, seeds=range(10), n_init: int = 1) -> pd.Series:
    """ARI of single-init K-means runs (different seeds) with the saved labels.

    The saved model uses ``n_init=50``, which hides K-means' dependence on
    its starting centroids. With one random start, the seed matters.
    """
    from sklearn.cluster import KMeans
    return pd.Series({s: adjusted_rand_score(km, KMeans(K, n_init=n_init, random_state=s).fit_predict(X))
                      for s in seeds}, name="ari_vs_saved")


# --- figures ---------------------------------------------------------------

def plot_dendrogram(X: np.ndarray, counties, k: int = K, path=DENDROGRAM_FIGURE, km=None, hc=None) -> None:
    """Ward dendrogram of all counties, coloured below the k-cluster cut.

    Branch colours follow ``CLUSTER_COLORS`` of the matched hierarchical
    ids (``hc``); leaf label colours show the K-means cluster (``km``).
    """
    Z = linkage(X, method=LINKAGE)
    cut = (Z[-k, 2] + Z[-k + 1, 2]) / 2  # between the k-th and (k-1)-th last merges
    palette = None
    if hc is not None:  # scipy hands out palette colours in leaf order
        leaves = dendrogram(Z, no_plot=True)["leaves"]
        order = list(dict.fromkeys(hc[i] for i in leaves))
        palette = [CLUSTER_COLORS[c] for c in order]
    fig, ax = plt.subplots(figsize=(8, 13))
    set_link_color_palette(palette)
    dendrogram(Z, labels=list(counties), orientation="left", color_threshold=cut,
               above_threshold_color="grey", leaf_font_size=8, ax=ax)
    set_link_color_palette(None)  # restore scipy's default
    ax.axvline(cut, ls="--", color="black", lw=1)
    ax.annotate(f"cut: k = {k}", (cut, ax.get_ylim()[1]), xytext=(4, -12),
                textcoords="offset points", fontsize=9)
    if km is not None:  # mark counties where K-means disagrees
        name_to_km = dict(zip(counties, km))
        for lbl in ax.get_yticklabels():
            lbl.set_color(CLUSTER_COLORS[name_to_km[lbl.get_text()]])
    ax.set(xlabel="Ward linkage distance (PC space)",
           title="Hierarchical clustering of PA counties (2024)\nbranch colour = Ward cluster, label colour = K-means cluster")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_kdistance(X: np.ndarray, path=KDISTANCE_FIGURE) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m in MIN_SAMPLES_RANGE:
        d = k_distances(X, m)
        ax.plot(np.arange(1, len(d) + 1), d, marker=".", lw=1.2, label=f"min_samples = {m}",
                alpha=1 if m == MIN_SAMPLES else 0.55)
    ax.axhline(EPS, ls="--", color="#d62728", lw=1)
    ax.annotate(f"eps = {EPS}", (1, EPS), xytext=(2, 4), textcoords="offset points", color="#d62728")
    ax.set(xlabel="counties sorted by k-distance", ylabel="distance to min_samples-th neighbour",
           title="DBSCAN k-distance plot (2024, PC space)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_methods(X: np.ndarray, labels: dict[str, np.ndarray], counties, path=METHODS_FIGURE) -> None:
    """PC1-PC2 scatter, one panel per method; disagreements / noise are labelled."""
    counties = np.asarray(counties)
    fig, axes = plt.subplots(1, len(labels), figsize=(5.2 * len(labels), 4.8), sharex=True, sharey=True)
    km = labels["kmeans"]
    for ax, (name, l) in zip(axes, labels.items()):
        for c in sorted(set(l)):
            m = l == c
            lab = "noise" if c == NOISE else (CLUSTER_NAMES[c] if name != "dbscan" else f"cluster {c}")
            style = {"marker": "x", "lw": 1.5} if c == NOISE else {"marker": "o", "edgecolor": "white", "lw": 0.5}
            ax.scatter(X[m, 0], X[m, 1], s=28, color=CLUSTER_COLORS.get(c, "#999999"), label=lab, **style)
        flag = (l == NOISE) if name == "dbscan" else (l != km)
        for i in np.flatnonzero(flag):
            ax.annotate(counties[i], X[i, :2], xytext=(3, 3), textcoords="offset points", fontsize=7)
        ax.set(title=METHOD_LABELS[name], xlabel="PC1 Urbanicity")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7, loc="lower right")
    axes[0].set_ylabel("PC2 Economic distress")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


# --- driver ----------------------------------------------------------------

def compare_methods(df: pd.DataFrame | None = None, pipe=None) -> dict[str, pd.DataFrame]:
    """Fit all three methods on the 2024 PC scores and build every Phase 8 table."""
    df, pipe, d24, X = load_space(df, pipe)
    counties = d24["county"].to_numpy()
    km = pipe.predict(d24)
    hc = fit_hierarchical(X, reference=km)
    db = fit_dbscan(X)
    labels = {"kmeans": km, "hierarchical": hc, "dbscan": db.labels_}

    # Every county-year, using the out-of-sample rules for other years.
    X_all = pc_scores(pipe, df)
    hc_all = hierarchical_predict(X, hc, X_all)
    db_all = dbscan_predict(db, X, X_all)
    is24 = (df["year"] == d24["year"].iloc[0]).to_numpy()
    assert (hc_all[is24] == hc).all() and (db_all[is24] == db.labels_).all(), \
        "out-of-sample rules must reproduce the 2024 labels"
    methods = df[["fips", "county", "year"]].copy()
    methods["kmeans"] = pipe.predict(df)
    methods["hierarchical"] = hc_all
    methods["hierarchical_name"] = methods["hierarchical"].map(CLUSTER_NAMES)
    methods["dbscan"] = db_all
    methods["dbscan_noise"] = (db_all == NOISE).astype(int)
    methods = methods.sort_values(["year", "fips"]).reset_index(drop=True)

    hier_prof = profile_clusters(d24, hc)
    return {
        "X": X, "d24": d24, "labels": labels,
        "methods": methods,
        "scores": method_scores(X, labels, d24["winner"].to_numpy()),
        "ari": ari_matrix(labels),
        "crosstab": kmeans_vs_hierarchical(km, hc),
        "dbscan_grid": dbscan_grid(X, counties, reference=km),
        "hierarchical_profiles": hier_prof,
        "kmeans_seed_ari": kmeans_seed_ari(X, km),
    }


def main() -> None:
    out = compare_methods()
    X, d24, labels = out["X"], out["d24"], out["labels"]
    COMPARE_DIR.mkdir(parents=True, exist_ok=True)
    out["methods"].to_csv(METHODS_FILE, index=False)
    out["scores"].round(4).to_csv(SCORES_FILE)
    out["ari"].round(4).to_csv(ARI_FILE)
    out["crosstab"].to_csv(CROSSTAB_FILE)
    out["dbscan_grid"].round(4).to_csv(DBSCAN_GRID_FILE, index=False)
    out["hierarchical_profiles"].round(4).to_csv(HIER_PROFILES_FILE)
    plot_dendrogram(X, d24["county"], km=labels["kmeans"], hc=labels["hierarchical"])
    plot_kdistance(X)
    plot_methods(X, labels, d24["county"])

    counties = d24["county"].to_numpy()
    print(f"Wrote Phase 8 tables to {COMPARE_DIR} and figures to {FIGURES_DIR}")
    print(out["scores"].drop(columns="label").round(3).to_string())
    print("\nAdjusted Rand index:\n" + out["ari"].round(3).to_string())
    print("\nK-means x hierarchical:\n" + out["crosstab"].to_string())
    moved = counties[labels["kmeans"] != labels["hierarchical"]]
    print(f"\nK-means and Ward disagree on: {', '.join(moved)}")
    print(f"DBSCAN noise (2024): {', '.join(counties[labels['dbscan'] == NOISE])}")
    noisy = out["methods"].groupby("county")["dbscan_noise"].sum()
    print(f"DBSCAN noise in >= 3 of 5 years: {', '.join(noisy[noisy >= 3].index)}")


if __name__ == "__main__":
    main()
