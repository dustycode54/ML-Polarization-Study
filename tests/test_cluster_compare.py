"""Phase 8: K-means vs hierarchical vs DBSCAN."""

import numpy as np
import pandas as pd
import pytest

from src.analysis import cluster_compare as cc
from src.analysis.cluster import CLUSTER_NAMES, fit_cluster_pipeline
from src.config import ELECTION_YEARS, N_COUNTIES
from src.data.build_dataset import OUT_FILE
from src.features.preprocess import load_modeling_data


@pytest.fixture(scope="module")
def out():
    if not OUT_FILE.exists():
        pytest.skip("run `python -m src.data.build_dataset` first")
    df = load_modeling_data()[3]
    return cc.compare_methods(df, fit_cluster_pipeline(df))


def test_match_labels_permutes_ids():
    ref = np.array([0, 0, 1, 1, 2, 2])
    assert (cc.match_labels(ref, np.array([2, 2, 0, 0, 1, 1])) == ref).all()
    # Noise stays noise.
    assert (cc.match_labels(ref, np.array([1, 1, 0, 0, -1, -1])) == [0, 0, 1, 1, -1, -1]).all()


def test_hierarchical_matches_kmeans_closely(out):
    km, hc = out["labels"]["kmeans"], out["labels"]["hierarchical"]
    assert set(hc) == set(CLUSTER_NAMES)
    assert (km == hc).mean() >= 0.9  # ids are matched, so agreement is meaningful
    assert out["ari"].loc["kmeans", "hierarchical"] > 0.8
    assert int(out["crosstab"].to_numpy().sum()) == N_COUNTIES
    # Ward is deterministic.
    assert (cc.fit_hierarchical(out["X"], reference=km) == hc).all()


def test_dbscan_noise_is_small_and_extreme(out):
    db = out["labels"]["dbscan"]
    counties = out["d24"]["county"].to_numpy()
    noise = set(counties[db == cc.NOISE])
    assert 1 <= len(noise) <= 0.15 * N_COUNTIES
    assert "Philadelphia" in noise
    # At the chosen eps the noise set does not depend on min_samples (3-5).
    grid = out["dbscan_grid"]
    at_eps = grid[np.isclose(grid["eps"], cc.EPS)]
    assert at_eps["noise_counties"].nunique() == 1


def test_out_of_sample_rules_reproduce_2024(out):
    X = out["X"]
    hc, db = out["labels"]["hierarchical"], out["labels"]["dbscan"]
    assert (cc.hierarchical_predict(X, hc, X) == hc).all()
    assert (cc.dbscan_predict(cc.fit_dbscan(X), X, X) == db).all()


def test_methods_file_contract(out):
    m = out["methods"]
    assert len(m) == N_COUNTIES * len(ELECTION_YEARS)
    assert not m.duplicated(["fips", "year"]).any()
    assert list(m.columns) == ["fips", "county", "year", "kmeans", "hierarchical",
                               "hierarchical_name", "dbscan", "dbscan_noise"]
    assert (m["dbscan_noise"] == (m["dbscan"] == cc.NOISE)).all()
    assert m[["kmeans", "hierarchical"]].isin(list(CLUSTER_NAMES)).all().all()


def test_scores_table(out):
    s = out["scores"]
    assert list(s.index) == cc.METHODS
    assert s.loc[["kmeans", "hierarchical"], "silhouette"].between(0, 1).all()
    assert s.loc["kmeans", "deterministic"] == False  # noqa: E712
    ari = out["ari"]
    np.testing.assert_allclose(np.diag(ari), 1.0)
    pd.testing.assert_frame_equal(ari, ari.T)
