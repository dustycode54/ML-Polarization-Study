"""Phase 4: PCA, K-means county types and the county_results contract."""

import joblib
import numpy as np
import pandas as pd
import pytest

from src.analysis import cluster as cl
from src.analysis.pca import PC_ANCHORS, PCA_FEATURES, fit_pca, loadings, n_components_for
from src.analysis.results import RESULT_COLUMNS, RESULTS_FILE, update_county_results
from src.data.build_dataset import OUT_FILE
from src.features.preprocess import load_modeling_data


@pytest.fixture(scope="module")
def df():
    if not OUT_FILE.exists():
        pytest.skip("run `python -m src.data.build_dataset` first")
    return load_modeling_data()[3]


@pytest.fixture(scope="module")
def pipe(df):
    return cl.fit_cluster_pipeline(df)


def test_pca_orientation_and_components(df):
    pca = fit_pca(cl.fit_year_rows(df))["pca"]
    L = loadings(pca, PCA_FEATURES, 2)
    for i, feat in PC_ANCHORS.items():
        assert L.iloc[:, i][feat] > 0
    assert n_components_for(pca) == 5
    assert np.cumsum(pca.explained_variance_ratio_)[4] >= 0.85


def test_pipeline_shape(pipe):
    assert [name for name, _ in pipe.steps] == ["align", "prep", "pca", "kmeans"]
    assert pipe["pca"].n_components_ == 5
    assert pipe["kmeans"].n_clusters == cl.K == len(cl.CLUSTER_NAMES)
    # Cluster ids are ordered by PC1 (rural -> urban).
    assert np.all(np.diff(pipe["kmeans"].cluster_centers_[:, 0]) > 0)


def test_cluster_names_match_members(df, pipe):
    d = cl.fit_year_rows(df)
    name = pd.Series(pipe.predict(d), index=d["county"]).map(cl.CLUSTER_NAMES)
    assert name["Philadelphia"] == name["Allegheny"] == "Urban & metro core"
    assert name["Chester"] == name["Montgomery"] == name["Cumberland"] == "Suburban & exurban"
    assert name["Potter"] == name["Fulton"] == name["Cameron"] == "Rural & small-town"


def test_saved_pipeline_matches_fresh_fit(df, pipe):
    if not cl.PIPELINE_FILE.exists():
        pytest.skip("run `python -m src.analysis.cluster` first")
    saved = joblib.load(cl.PIPELINE_FILE)
    assert (saved.predict(df) == pipe.predict(df)).all()


def test_year_aligner(df, pipe):
    aligner = pipe["align"]
    d24 = cl.fit_year_rows(df)
    # Identity on the reference year and on frames without a year column.
    pd.testing.assert_frame_equal(aligner.transform(d24)[PCA_FEATURES], d24[PCA_FEATURES].astype(float))
    no_year = d24.drop(columns="year")
    assert aligner.transform(no_year) is no_year
    assert (pipe.predict(no_year) == pipe.predict(d24)).all()
    # Every aligned year has the 2024 mean and SD.
    out = aligner.transform(df)
    stats = out.groupby(df["year"])[PCA_FEATURES].agg(["mean", "std"])
    for year in stats.index:
        np.testing.assert_allclose(stats.loc[year], stats.loc[2024], rtol=1e-6, atol=1e-6)


def test_types_are_stable_across_years(df, pipe):
    """With year alignment, few counties change type (no business-cycle artefact)."""
    labels = pd.DataFrame({"fips": df["fips"], "year": df["year"], "c": pipe.predict(df)})
    changed = (labels.pivot(index="fips", columns="year", values="c").nunique(axis=1) > 1).sum()
    assert changed <= 10
    sizes = labels.groupby("year")["c"].value_counts().unstack()
    assert (sizes.max() - sizes.min()).max() <= 5


def test_county_results_contract(df):
    if not RESULTS_FILE.exists():
        pytest.skip("run `python -m src.analysis.cluster` first")
    res = pd.read_csv(RESULTS_FILE, dtype={"fips": str})
    assert list(res.columns) == RESULT_COLUMNS
    assert len(res) == 335 and not res.duplicated(["fips", "year"]).any()
    filled = ["fips", "county", "year", "actual_winner", "cluster", "cluster_name", "pc1", "pc2"]
    assert not res[filled].isna().any().any()
    assert set(res["cluster"]) == set(cl.CLUSTER_NAMES)
    assert (res["cluster"].map(cl.CLUSTER_NAMES) == res["cluster_name"]).all()
    merged = res.merge(df[["fips", "year", "winner"]], on=["fips", "year"])
    assert (merged["actual_winner"] == merged["winner"]).all()


def test_update_county_results_keeps_other_columns(tmp_path, monkeypatch, df):
    import src.analysis.results as results
    monkeypatch.setattr(results, "RESULTS_FILE", tmp_path / "county_results.csv")
    base = df[["fips", "county", "year"]].assign(cluster=1)
    update_county_results(base)
    out = update_county_results(df[["fips", "year"]].assign(p_rep=0.5))
    assert (out["cluster"] == 1).all() and (out["p_rep"] == 0.5).all()
    assert list(out.columns) == RESULT_COLUMNS
    with pytest.raises(ValueError):
        update_county_results(df[["fips", "year"]].assign(not_a_column=1))
    with pytest.raises(ValueError):
        update_county_results(base.head(10))
