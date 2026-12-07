"""Steps 4.2-4.4: K-means "county types".

``Pipeline([align, prep (impute + scale), PCA(n), KMeans(k++, n_init=50)])``
fit on the 2024 rows (one row per county; step 4.2), then applied to every
year.

* **Year alignment** (``YearAligner``). Statewide levels drift a lot between
  elections. Measured in 2024 standard deviations, the 2020 unemployment
  rate (COVID) is +8.5 SD above 2024, 2012 is +6.6 SD (recession), and the
  veteran share is +3 SD in 2008. Projected onto the raw 2024 scale, almost
  every county looked "rural, distressed" before 2024, so clusters measured
  the year rather than the county. The aligner z-scores each feature within
  its election year and rescales it to the 2024 mean/SD. A county's type in
  any year is then its position *relative to PA that year*, and Phase 7
  migration shows relative change. It is the identity on 2024 rows and on
  rows without a ``year`` (the app's what-if inputs).

* **n = 5 components** (86% of the variance, ``VARIANCE_TARGET`` in ``pca.py``).
* **k = 3** (``K``). It is chosen in ``notebooks/03_pca_clustering.ipynb`` from
  the k = 2-10 sweep (``k_sweep``): it has the best silhouette after the
  trivial k = 2, and it is the largest k whose solution is identical across
  K-means seeds and reasonably stable under bootstrap resampling
  (``stability``). k = 5 looks more detailed, but different seeds give
  different partitions, so its "types" would be an accident of
  ``random_state``.
* Cluster ids are **ordered by PC1** (0 = most rural, ``K - 1`` = most
  urban), so ``CLUSTER_NAMES`` stays attached to the right group on refit.

Outputs (``python -m src.analysis.cluster``):

* ``models/cluster_pipeline.joblib``: the fitted pipeline (input: dataset
  rows with a ``year`` column, or a feature-only frame treated as 2024). ``predict(df)`` ->
  cluster id; ``transform(df)`` -> distance to each centroid;
  ``[:-1].transform(df)`` -> PC scores. Do not call ``fit`` on it again;
  use ``fit_cluster_pipeline``, which also fixes the PC signs and cluster order.
* ``outputs/county_results.csv``: ``cluster``, ``cluster_name``, ``pc1``, ``pc2``
  (plus ids and ``actual_winner``) for all 335 county-years.
* ``outputs/cluster_profiles.csv``: one row per cluster (2024).
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import Pipeline

from src.config import MODELS_DIR, OUTPUTS_DIR, RANDOM_STATE
from src.analysis.pca import FIT_YEAR, PCA_FEATURES, fit_pca, n_components_for
from src.analysis.results import update_county_results
from src.features.preprocess import load_modeling_data

CLUSTER_FEATURES = PCA_FEATURES
K = 3
N_INIT = 50
K_RANGE = range(2, 11)

# Ordered by PC1 centroid (most rural first). Named from the 2024 profiles.
CLUSTER_NAMES = {
    0: "Rural & small-town",
    1: "Suburban & exurban",
    2: "Urban & metro core",
}

PIPELINE_FILE = MODELS_DIR / "cluster_pipeline.joblib"
PROFILES_FILE = OUTPUTS_DIR / "cluster_profiles.csv"

# Columns summarised in the profiles, in their original (display) units.
PROFILE_COLUMNS = [
    "pct_bachelors", "pct_white_nh", "pct_black", "pct_hispanic", "pct_foreign_born",
    "median_age", "pct_veterans", "population", "density", "pop_change_pct",
    "median_hh_income_2024usd", "pct_poverty", "unemployment_rate", "pct_manufacturing",
    "pct_ag_mining", "pct_owner_occupied", "median_home_value_2024usd", "rucc",
]


def fit_year_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["year"] == FIT_YEAR].reset_index(drop=True)


class YearAligner(TransformerMixin, BaseEstimator):
    """Map each year's features onto the reference year's distribution.

    ``fit`` learns each feature's mean and SD per ``year``. ``transform``
    replaces ``x`` in year ``t`` with
    ``(x - mean_t) / sd_t * sd_ref + mean_ref``. Rows from the reference
    year, from years not seen in ``fit``, or in a frame without a ``year``
    column pass through unchanged.
    """

    def __init__(self, features=CLUSTER_FEATURES, reference_year: int = FIT_YEAR, year_col: str = "year"):
        self.features = features
        self.reference_year = reference_year
        self.year_col = year_col

    def fit(self, X: pd.DataFrame, y=None):
        feats = list(self.features)
        g = X.groupby(self.year_col)[feats]
        self.mean_, self.std_ = g.mean(), g.std(ddof=0)
        if self.reference_year not in self.mean_.index:
            raise ValueError(f"reference year {self.reference_year} not in the data")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.year_col not in X:
            return X
        feats = list(self.features)
        X = X.astype(dict.fromkeys(feats, float))  # copy; rucc is int-coded
        ref_m, ref_s = self.mean_.loc[self.reference_year], self.std_.loc[self.reference_year]
        for year in set(X[self.year_col]) & set(self.mean_.index) - {self.reference_year}:
            rows = X[self.year_col] == year
            z = (X.loc[rows, feats] - self.mean_.loc[year]) / self.std_.loc[year]
            X.loc[rows, feats] = z * ref_s + ref_m
        return X

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None else self.features, dtype=object)


def _kmeans(k: int, seed: int = RANDOM_STATE, n_init: int = N_INIT) -> KMeans:
    return KMeans(n_clusters=k, init="k-means++", n_init=n_init, random_state=seed)


def fit_cluster_pipeline(df: pd.DataFrame, k: int = K, n_components: int | None = None) -> Pipeline:
    """Fit align -> prep -> PCA(n) -> KMeans(k).

    ``df`` is the full county-year table: the aligner learns every year's
    statistics, and the rest of the pipeline is fit on the 2024 rows only.
    ``n_components`` defaults to the 85%-variance rule. Clusters are
    relabelled in PC1 order by refitting K-means from the sorted centroids,
    which reproduces the same partition with ordered ids.
    """
    aligner = YearAligner().fit(df)
    df = fit_year_rows(df)
    if n_components is None:
        n_components = n_components_for(fit_pca(df)["pca"])
    pca_pipe = fit_pca(df, CLUSTER_FEATURES, n_components)
    scores = pca_pipe.transform(df)

    first = _kmeans(k).fit(scores)
    centers = first.cluster_centers_[np.argsort(first.cluster_centers_[:, 0])]
    km = KMeans(n_clusters=k, init=centers, n_init=1, random_state=RANDOM_STATE).fit(scores)
    assert adjusted_rand_score(first.labels_, km.labels_) == 1.0, "relabelling changed the partition"

    return Pipeline([("align", aligner), ("prep", pca_pipe["prep"]), ("pca", pca_pipe["pca"]), ("kmeans", km)])


def pc_scores(pipe: Pipeline, df: pd.DataFrame) -> np.ndarray:
    return np.asarray(pipe[:-1].transform(df))


def assign(pipe: Pipeline, df: pd.DataFrame) -> pd.DataFrame:
    """Cluster id/name and PC1/PC2 for every row of ``df`` (any year)."""
    scores = pc_scores(pipe, df)
    out = df[["fips", "county", "year"]].copy()
    out["actual_winner"] = df["winner"].to_numpy()
    out["cluster"] = pipe.predict(df)
    out["cluster_name"] = out["cluster"].map(CLUSTER_NAMES)
    out["pc1"] = scores[:, 0].round(4)
    out["pc2"] = scores[:, 1].round(4)
    return out


def k_sweep(df: pd.DataFrame, ks=K_RANGE, n_components: int | None = None) -> pd.DataFrame:
    """Inertia (elbow) and mean silhouette for each k, in the PCA space K-means sees."""
    if n_components is None:
        n_components = n_components_for(fit_pca(df)["pca"])
    scores = fit_pca(df, CLUSTER_FEATURES, n_components).transform(df)
    rows = []
    for k in ks:
        km = _kmeans(k).fit(scores)
        rows.append({"k": k, "inertia": km.inertia_,
                     "silhouette": silhouette_score(scores, km.labels_),
                     "smallest_cluster": np.bincount(km.labels_).min()})
    return pd.DataFrame(rows)


def stability(df: pd.DataFrame, ks=K_RANGE, n_seeds: int = 10, n_boot: int = 50,
              n_components: int | None = None) -> pd.DataFrame:
    """How reproducible is each k?

    * ``seed_ari_min``: worst adjusted Rand index between the ``random_state=42``
      solution and solutions from ``n_seeds`` other seeds (1.0 = always the same).
    * ``boot_ari_mean`` / ``boot_ari_p10``: fit on a bootstrap resample of
      the counties, predict all of them, and compare with the full-data labels.
    """
    if n_components is None:
        n_components = n_components_for(fit_pca(df)["pca"])
    scores = fit_pca(df, CLUSTER_FEATURES, n_components).transform(df)
    rng = np.random.default_rng(RANDOM_STATE)
    rows = []
    for k in ks:
        ref = _kmeans(k).fit(scores).labels_
        seed_ari = [adjusted_rand_score(ref, _kmeans(k, seed).fit_predict(scores))
                    for seed in range(n_seeds)]
        boot = []
        for b in range(n_boot):
            idx = rng.choice(len(scores), len(scores), replace=True)
            km = _kmeans(k, b, n_init=10).fit(scores[idx])
            boot.append(adjusted_rand_score(ref, km.predict(scores)))
        rows.append({"k": k, "seed_ari_min": min(seed_ari), "boot_ari_mean": np.mean(boot),
                     "boot_ari_p10": np.percentile(boot, 10)})
    return pd.DataFrame(rows)


def profile_clusters(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Per-cluster size, vote outcome and feature means (display units).

    Population and density use the median because a few large counties
    (Philadelphia, Allegheny) dominate the mean.
    """
    d = df.assign(cluster=labels)
    g = d.groupby("cluster")
    prof = g[PROFILE_COLUMNS].mean()
    prof[["population", "density"]] = g[["population", "density"]].median()
    prof = prof.rename(columns={"population": "population_median", "density": "density_median"})
    prof.insert(0, "cluster_name", prof.index.map(CLUSTER_NAMES))
    prof.insert(1, "n_counties", g.size())
    prof.insert(2, "r_win_rate", g["winner"].apply(lambda s: (s == "R").mean()))
    prof.insert(3, "mean_margin", g["margin"].mean())
    prof.insert(4, "pooled_margin", g.apply(
        lambda x: (x["rep_votes"].sum() - x["dem_votes"].sum())
        / (x["rep_votes"].sum() + x["dem_votes"].sum()) * 100, include_groups=False))
    prof["counties"] = g["county"].apply(lambda s: ", ".join(sorted(s)))
    return prof


def main() -> None:
    _, _, _, df = load_modeling_data()
    fit_rows = fit_year_rows(df)
    pipe = fit_cluster_pipeline(df)

    PIPELINE_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, PIPELINE_FILE)
    print(f"Wrote {PIPELINE_FILE} (PCA {pipe['pca'].n_components_} components, k = {K})")

    results = update_county_results(assign(pipe, df))
    print(f"Wrote county_results.csv ({len(results)} rows)")

    prof = profile_clusters(fit_rows, pipe.predict(fit_rows))
    prof.round(4).to_csv(PROFILES_FILE)
    print(f"Wrote {PROFILES_FILE}")
    print(prof[["cluster_name", "n_counties", "r_win_rate", "mean_margin", "pooled_margin"]].round(2).to_string())


if __name__ == "__main__":
    main()
