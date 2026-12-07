"""Phases 5-6: classifier training, evaluation, interpretation and hand-off files.

The artifact tests read what ``python -m src.models.train`` wrote and skip if
it has not been run; the rest are fast unit tests.
"""

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from src.analysis.results import RESULTS_FILE
from src.data.build_dataset import OUT_FILE
from src.features.preprocess import MODEL_FEATURES, load_modeling_data, make_pipeline
from src.models import capacity, evaluate, interpret, train


@pytest.fixture(scope="module")
def data():
    if not OUT_FILE.exists():
        pytest.skip("run `python -m src.data.build_dataset` first")
    return load_modeling_data()


@pytest.fixture(scope="module")
def metrics():
    if not train.METRICS_FILE.exists():
        pytest.skip("run `python -m src.models.train` first")
    return json.loads(train.METRICS_FILE.read_text())


@pytest.fixture(scope="module")
def classifier():
    if not train.CLASSIFIER_FILE.exists():
        pytest.skip("run `python -m src.models.train` first")
    return joblib.load(train.CLASSIFIER_FILE)


# --- model definitions -----------------------------------------------------

def test_candidates_use_model_features_and_balance(data):
    _, y, *_ = data
    cands = train.candidates(y)
    assert [c.name for c in cands] == ["logreg", "tree", "forest", "gboost", "xgboost"]
    for c in cands:
        cols = [col for _, _, cs in c.pipeline["prep"].transformers for col in cs]
        assert sorted(cols) == sorted(MODEL_FEATURES), c.name
        assert all(k.startswith("model__") for k in c.grid)
    # XGBoost's balancing weight is #D / #R (< 1 because R is the majority).
    spw = train.candidates(y)[-1].grid["model__scale_pos_weight"]
    assert spw[0] == 1.0 and spw[1] == pytest.approx((y == 0).sum() / (y == 1).sum(), abs=1e-3)


def test_extra_candidates_share_the_pipeline():
    cands = train.extra_candidates()
    assert tuple(c.name for c in cands) == train.EXTRA_MODELS
    for c in cands:
        cols = [col for _, _, cs in c.pipeline["prep"].transformers for col in cs]
        assert sorted(cols) == sorted(MODEL_FEATURES), c.name
        # Every grid key must be a real parameter of the pipeline.
        assert set(c.grid) <= set(c.pipeline.get_params()), c.name
    svm_linear, svm_rbf, mlp = (c.pipeline["model"] for c in cands)
    for m, kernel in ((svm_linear, "linear"), (svm_rbf, "rbf")):
        assert m.estimator.kernel == kernel and m.estimator.class_weight == "balanced"
        assert m.method == "sigmoid" and m.ensemble is False  # Platt scaling, one SVC
    assert mlp.early_stopping
    # Step 6.2: small architectures only.
    sizes = cands[2].grid["model__hidden_layer_sizes"]
    assert all(len(h) <= 2 and max(h) <= 32 for h in sizes)


def test_extra_models_have_probabilities(data):
    X, y, *_ = data
    for c in train.extra_candidates():
        p = c.pipeline.fit(X, y).predict_proba(X)
        assert p.shape == (len(X), 2) and np.allclose(p.sum(1), 1), c.name


def test_choose_final_one_standard_error_rule():
    def s(mean, std=0.1):
        return {"nested_cv": {"pr_auc_d": {"mean": mean, "std": std}}}

    # XGBoost is best, LR is within 1 SE (0.1 / sqrt(5) = 0.045): LR wins.
    assert train.choose_final({"logreg": s(0.80), "xgboost": s(0.84)}) == "logreg"
    # LR is more than 1 SE behind: the best model wins.
    assert train.choose_final({"logreg": s(0.70), "xgboost": s(0.84)}) == "xgboost"
    # Baselines are never chosen, even if they score best.
    assert train.choose_final({"logreg": s(0.70), "pca_logreg": s(0.99)}) == "logreg"
    # Phase 6 models are compared but only chosen when explicitly allowed.
    assert train.choose_final({"logreg": s(0.70), "svm_linear": s(0.90)}) == "logreg"
    assert train.choose_final({"logreg": s(0.70), "svm_linear": s(0.90)}, include_extra=True) == "svm_linear"
    # ... and they also widen nothing: the 1-SE band comes from eligible models only.
    assert train.choose_final({"logreg": s(0.80), "voting": s(0.84), "svm_linear": s(0.99)}) == "logreg"


def test_temporal_holdout_scores_only_2024(data):
    X, y, _, df = data
    pipe = make_pipeline(DummyClassifier(strategy="most_frequent"), MODEL_FEATURES)
    scores, p = train.temporal_holdout(pipe, X, y, df)
    assert len(p) == (df["year"] == train.HOLDOUT_YEAR).sum() == 67
    assert scores["accuracy"] == pytest.approx((y[df["year"] == 2024] == 1).mean())


def test_score_predictions_matches_sklearn_scorers(data):
    X, y, groups, _ = data
    from sklearn.model_selection import cross_validate

    from src.features.preprocess import SCORING, get_cv

    pipe = make_pipeline(LogisticRegression(class_weight="balanced", max_iter=5000), MODEL_FEATURES)
    # One fold, scored both ways, must agree.
    tr, te = next(get_cv().split(X, y, groups))
    p = pipe.fit(X.iloc[tr], y.iloc[tr]).predict_proba(X.iloc[te])[:, 1]
    ours = evaluate.score_predictions(y.iloc[te], p)
    cv = cross_validate(pipe, X, y, groups=groups, cv=[(tr, te)], scoring=SCORING)
    for m in SCORING:
        assert ours[m] == pytest.approx(cv[f"test_{m}"][0]), m


def test_unscaled_tree_makes_the_same_splits(data):
    X, y, *_ = data
    pipe = interpret.rules_tree(X, y)
    raw = pipe["prep"].get_feature_names_out()
    t = interpret._unscale_thresholds(pipe)
    leaves_z = pipe["model"].apply(pipe["prep"].transform(X))
    leaves_raw = t.apply(X[list(raw)].astype(float))
    assert (leaves_z == leaves_raw).all()


# --- saved artifacts (hand-off contracts) ----------------------------------

def test_classifier_contract(classifier, data):
    X, y, _, df = data
    assert list(classifier.classes_) == [0, 1]  # predict_proba[:, 1] = p_rep
    p_full = classifier.predict_proba(df)[:, 1]          # whole dataset table
    p_feat = classifier.predict_proba(X[MODEL_FEATURES])[:, 1]  # feature-only frame
    np.testing.assert_allclose(p_full, p_feat)
    assert ((p_full >= 0) & (p_full <= 1)).all()
    # Missing inputs are imputed (the app's what-if page may send partial rows).
    row = X[MODEL_FEATURES].iloc[[0]].copy()
    row.iloc[0, 0] = np.nan
    assert np.isfinite(classifier.predict_proba(row)).all()


def test_metrics_json(metrics):
    models = metrics["models"]
    assert set(train.MODEL_LABELS) | set(train.BASELINE_LABELS) == set(models)
    assert metrics["final_model"] in train.MODEL_LABELS
    for name, m in models.items():
        for kind in ("grid_cv", "nested_cv"):
            for metric in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc_d"):
                assert {"mean", "std"} <= set(m[kind][metric]), (name, kind, metric)
        assert {"pr_auc_d", "roc_auc", "accuracy"} <= set(m["temporal_holdout"])
        assert len(m["curves_oof"]["roc"]["fpr"]) == len(m["curves_oof"]["roc"]["tpr"])
        assert np.sum(m["confusion_matrix_oof"]["matrix"]) == metrics["n_rows"] == 335
    # Every real model clearly beats always-R on the headline score.
    floor = models["majority"]["nested_cv"]["pr_auc_d"]["mean"]
    for name in train.MODEL_LABELS:
        assert models[name]["nested_cv"]["pr_auc_d"]["mean"] > floor + 0.3, name
    assert metrics["shap"]["model"] == metrics["final_model"]
    assert metrics["final_model"] not in train.EXTRA_MODELS
    assert metrics["final_model_if_extra_eligible"] in train.MODEL_LABELS


def test_capacity_block(metrics):
    cap = metrics["capacity"]
    gaps = cap["overfit_gaps"]
    assert set(gaps) == set(train.MODEL_LABELS)
    for name, g in gaps.items():
        assert g["gap"] == pytest.approx(g["train"] - g["cv"], abs=1e-3), name
    curves = cap["validation_curves"]
    assert {(c["model"], c["param"]) for c in curves} == {
        (m, p.removeprefix("model__").removeprefix("estimator__")) for m, p, *_ in capacity.CURVES}
    for c in curves:
        n = len(c["values"])
        assert n == len(c["train_mean"]) == len(c["cv_mean"]) == len(c["cv_std"]), c["label"]
        assert c["tuned_value"] in c["values"], c["label"]
    assert capacity.FIGURE.exists()


def test_county_results_predictions(data, classifier):
    if not RESULTS_FILE.exists():
        pytest.skip("run `python -m src.models.train` first")
    _, _, _, df = data
    res = pd.read_csv(RESULTS_FILE, dtype={"fips": str})
    assert res[["pred_winner", "p_rep"]].notna().all().all()
    assert ((res["p_rep"] >= 0.5) == (res["pred_winner"] == "R")).all()
    # p_rep is out-of-fold, not the final model's in-sample fit.
    merged = df[["fips", "year"]].merge(res, on=["fips", "year"])
    in_sample = classifier.predict_proba(df)[:, 1]
    assert not np.allclose(merged["p_rep"], in_sample, atol=1e-3)
    assert (merged["pred_winner"] == merged["actual_winner"]).mean() > 0.85


def test_shap_values_add_up(classifier, metrics, data):
    if not interpret.SHAP_FILE.exists():
        pytest.skip("run `python -m src.models.train` first")
    _, _, _, df = data
    sv = pd.read_csv(interpret.SHAP_FILE, dtype={"fips": str})
    assert list(sv.columns[:2]) == ["fips", "year"]
    assert sorted(sv.columns[2:]) == sorted(MODEL_FEATURES)
    assert len(sv) == 335 and not sv.duplicated(["fips", "year"]).any()
    # Local accuracy: base value + sum of SHAP = the model's raw output.
    merged = df.merge(sv[["fips", "year"]].assign(total=sv[MODEL_FEATURES].sum(axis=1)), on=["fips", "year"])
    raw = metrics["shap"]["base_value"] + merged["total"]
    if metrics["shap"]["units"] == "log-odds of R":
        expected = classifier.decision_function(merged) if hasattr(classifier, "decision_function") \
            else np.log(classifier.predict_proba(merged)[:, 1] / classifier.predict_proba(merged)[:, 0])
    else:
        expected = classifier.predict_proba(merged)[:, 1]
    np.testing.assert_allclose(raw, expected, atol=1e-3)
