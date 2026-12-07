"""Phase 9: outlier flags, merge into county_results, persistent outliers."""

import pandas as pd
import pytest

from src.analysis import outliers as ol
from src.analysis.cluster_compare import METHODS_FILE
from src.analysis.results import RESULTS_FILE
from src.config import ELECTION_YEARS, N_COUNTIES
from src.models.interpret import SHAP_FILE


def _toy(p_rep, actual, pred=None):
    pred = pred if pred is not None else ["R" if p > 0.5 else "D" for p in p_rep]
    return pd.DataFrame({"p_rep": p_rep, "actual_winner": actual, "pred_winner": pred})


def test_model_flags_confident_miss():
    df = _toy([0.95, 0.05, 0.6, 0.15, 0.9], ["D", "R", "D", "D", "R"])
    f = ol.model_flags(df, quantile=0.8)
    assert f["confident_miss"].tolist() == [True, True, False, False, False]
    assert f["residual"].round(2).tolist() == [0.95, 0.95, 0.6, 0.15, 0.1]
    assert f["high_residual"].sum() >= 1


def test_cluster_majority_and_vote():
    df = pd.DataFrame({
        "year": [2024] * 5 + [2020] * 2,
        "cluster": [0, 0, 0, 1, 1, 0, 0],
        "actual_winner": ["R", "R", "D", "D", "R", "R", "D"],
        "centroid_distance": [1, 1, 1, 1, 1, 1, 9],
        "dbscan_noise": [0, 0, 0, 0, 0, 0, 1],
    })
    maj = ol.cluster_majority(df)
    assert maj.iloc[:3].tolist() == ["R"] * 3
    assert maj.iloc[3:].isna().all()  # ties have no majority
    f = ol.cluster_flags(df, quantile=0.9)
    assert f["cluster_vote"].tolist() == [False, False, True, False, False, False, False]
    assert f["far_centroid"].tolist()[-1] and f["dbscan_noise"].tolist()[-1]


def test_outlier_type_rule():
    def g(**flags):
        base = {f: [False] * 5 for f in ol.FLAGS}
        base.update({k: v for k, v in flags.items()})
        return pd.DataFrame(base)
    assert ol.outlier_type(g(confident_miss=[1, 1, 0, 0, 0])) == "model miss"
    assert ol.outlier_type(g(confident_miss=[1, 0, 0, 0, 0], cluster_vote=[0, 1, 1, 1, 1])) == "cluster misfit"
    assert ol.outlier_type(g(cluster_vote=[1, 0, 0, 0, 0], dbscan_noise=[0, 1, 1, 0, 0])) == "extreme profile"


@pytest.fixture(scope="module")
def run():
    if not (RESULTS_FILE.exists() and METHODS_FILE.exists() and SHAP_FILE.exists()):
        pytest.skip("run Phases 4, 5 and 8 first")
    return ol.run()


def test_flags_table(run):
    f = run["flags"]
    assert len(f) == N_COUNTIES * len(ELECTION_YEARS)
    assert not f.duplicated(["fips", "year"]).any()
    assert (f["is_outlier"] == (f[ol.FLAGS].any(axis=1))).all()
    assert ((f["outlier_reason"] != "") == (f["is_outlier"] == 1)).all()
    # Each "top 5%" flag marks about 5% of rows.
    for flag in ["high_residual", "far_centroid"]:
        assert 0.03 <= f[flag].mean() <= 0.07
    # A confident miss is always wrong.
    cm = f[f["confident_miss"]]
    assert (cm["actual_winner"] != cm["pred_winner"]).all()
    # Outliers are a minority.
    assert f["is_outlier"].mean() < 0.3


def test_persistent_outliers_have_explanations(run):
    p = run["persistent"]
    assert (p["years_flagged"] >= ol.PERSISTENT_MIN_YEARS).all()
    assert (p["explanation"] != "").all(), "add an EXPLANATIONS entry for every persistent outlier"
    assert set(p["outlier_type"]) <= set(ol.OUTLIER_TYPES)
    assert {"Philadelphia", "Cumberland"} <= set(p["county"])
    assert p.loc[p["county"] == "Philadelphia", "outlier_type"].item() == "extreme profile"
    assert p.loc[p["county"] == "Cumberland", "outlier_type"].item() == "model miss"
