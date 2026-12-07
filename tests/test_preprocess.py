"""Steps 3.1-3.3: shared preprocessing pipeline, grouped CV and feature selection."""

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import cross_validate
from sklearn.tree import DecisionTreeClassifier

from src.data.build_dataset import OUT_FILE
from src.features.build_features import FEATURES, LEAKY_COLUMNS, REDUNDANT_FEATURES
from src.features.preprocess import (
    MODEL_FEATURES, PR_AUC_D, SCORING, build_preprocessor, get_cv, load_modeling_data,
    make_pipeline,
)
from src.features.selection import ranking_table


@pytest.fixture(scope="module")
def data():
    if not OUT_FILE.exists():
        pytest.skip("run `python -m src.data.build_dataset` first")
    return load_modeling_data()


def test_load_modeling_data(data):
    X, y, groups, df = data
    assert list(X.columns) == FEATURES
    assert set(y.unique()) == {0, 1}
    assert (y == (df["winner"] == "R")).all()
    assert groups.nunique() == 67 and len(X) == len(y) == len(groups) == 335


def test_preprocessor_scales_and_keeps_names(data):
    X, *_ = data
    Xt = build_preprocessor().fit_transform(X)
    assert isinstance(Xt, pd.DataFrame)
    assert set(Xt.columns) == set(FEATURES)
    assert np.allclose(Xt.mean(), 0, atol=1e-9)
    assert np.allclose(Xt.std(ddof=0), 1, atol=1e-9)


def test_preprocessor_drops_other_columns_and_imputes(data):
    X, _, _, df = data
    prep = build_preprocessor(MODEL_FEATURES).fit(df)  # full table, incl. targets
    assert set(prep.get_feature_names_out()) == set(MODEL_FEATURES)
    holes = df.head(3).astype({"rucc": float})
    holes.loc[:, ["pct_bachelors", "rucc"]] = np.nan
    out = prep.transform(holes)
    assert not out.isna().any().any()


def test_log1p_option(data):
    X, *_ = data
    prep = build_preprocessor(log1p_features=["pct_black"]).fit(X)
    raw = build_preprocessor().fit(X)
    # Scaled either way, but the logged column is a different (less skewed) shape.
    assert prep.transform(X)["pct_black"].skew() < raw.transform(X)["pct_black"].skew()
    with pytest.raises(ValueError):
        build_preprocessor(["pct_bachelors"], log1p_features=["pct_black"])


def test_cv_groups_never_split(data):
    X, y, groups, _ = data
    seen = []
    for train, test in get_cv().split(X, y, groups):
        assert not set(groups.iloc[train]) & set(groups.iloc[test])
        assert 0.7 < y.iloc[test].mean() < 0.9  # stratified around the 81% R share
        seen.extend(test)
    assert sorted(seen) == list(range(len(X)))  # each row tested exactly once


def test_cv_is_reproducible(data):
    X, y, groups, _ = data
    a = [tuple(te) for _, te in get_cv().split(X, y, groups)]
    b = [tuple(te) for _, te in get_cv().split(X, y, groups)]
    assert a == b


def test_pr_auc_d_matches_manual(data):
    X, y, *_ = data
    pipe = make_pipeline(LogisticRegression(max_iter=5000), MODEL_FEATURES).fit(X, y)
    p_rep = pipe.predict_proba(X)[:, 1]
    assert PR_AUC_D(pipe, X, y) == pytest.approx(average_precision_score(y == 0, 1 - p_rep))


def test_scorers_independent_of_order(data):
    """Regression test: sklearn's multi-metric scorer caches predict_proba by
    method name, so a ``pos_label=0`` scorer would corrupt the others."""
    X, y, groups, _ = data
    pipe = make_pipeline(DecisionTreeClassifier(max_depth=3, random_state=0), MODEL_FEATURES)
    fwd = cross_validate(pipe, X, y, groups=groups, cv=get_cv(), scoring=SCORING)
    rev = cross_validate(pipe, X, y, groups=groups, cv=get_cv(), scoring=dict(reversed(SCORING.items())))
    for name in SCORING:
        assert np.allclose(fwd[f"test_{name}"], rev[f"test_{name}"]), name
    assert fwd["test_roc_auc"].mean() > 0.8  # not inverted


def test_pr_auc_d_baseline(data):
    """A no-skill model's PR-AUC (D) is about the D share (~0.19), not ~0.81."""
    X, y, groups, _ = data
    pipe = make_pipeline(DummyClassifier(strategy="prior"), MODEL_FEATURES)
    res = cross_validate(pipe, X, y, groups=groups, cv=get_cv(), scoring={"d": PR_AUC_D})
    assert res["test_d"].mean() == pytest.approx(1 - y.mean(), abs=0.05)


def test_model_features():
    assert set(MODEL_FEATURES) <= set(FEATURES)
    assert not set(MODEL_FEATURES) & set(LEAKY_COLUMNS)
    assert not set(MODEL_FEATURES) & set(REDUNDANT_FEATURES)
    assert len(MODEL_FEATURES) == len(set(MODEL_FEATURES)) == 15


def test_ranking_table(data):
    X, y, *_ = data
    table = ranking_table(X, y)
    assert set(table.index) == set(FEATURES)
    assert sorted(table["rfe_rank"]) == list(range(1, len(FEATURES) + 1))
    for col in ["f_rank", "mi_rank", "rf_rank"]:
        assert table[col].between(1, len(FEATURES)).all()
    assert table["mean_rank"].is_monotonic_increasing
    assert table.loc[table["redundant"]].index.sort_values().tolist() == sorted(REDUNDANT_FEATURES)
