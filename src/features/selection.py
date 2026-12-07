"""Step 3.3: feature-selection comparison (L7).

Four families of methods rank the 18 frozen ``FEATURES``:

* **unsupervised**: drop one feature from each pair with |r| > 0.85
  (``REDUNDANT_FEATURES``, from the EDA). It does not look at the target.
* **filter**: ``f_classif`` (ANOVA F, linear separation of the class means)
  and ``mutual_info_classif`` (any dependence, including non-linear).
* **wrapper**: ``RFE`` with a balanced L2 logistic regression, eliminating
  one feature at a time down to one, which gives a full ranking.
* **intrinsic**: impurity importances of a balanced random forest.

``ranking_table`` puts them side by side. ``evaluate_feature_sets`` and
``selectkbest_curve`` then check with grouped CV whether a smaller set
actually predicts better. The rankings are fit on all 335 rows (descriptive
only). Picking a subset from them and then scoring it on the same rows is
slightly optimistic, so ``selectkbest_curve`` also runs the selection *inside*
each training fold for an unbiased comparison.

All inputs go through the shared preprocessing (``src.features.preprocess``),
and every model uses ``RANDOM_STATE``.
"""

from collections.abc import Mapping, Sequence

import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, SelectKBest, f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE
from src.features.build_features import ORDINAL_FEATURES, REDUNDANT_FEATURES
from src.features.preprocess import PR_AUC_D, build_preprocessor, get_cv, make_pipeline

# Scores shown in the comparison tables (subset of preprocess.SCORING).
EVAL_SCORING = {"pr_auc_d": PR_AUC_D, "roc_auc": "roc_auc", "balanced_accuracy": "balanced_accuracy"}


def logistic() -> LogisticRegression:
    """Balanced L2 logistic regression used for the wrapper and evaluations."""
    return LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)


def random_forest() -> RandomForestClassifier:
    """Balanced random forest used for intrinsic importances and evaluations."""
    return RandomForestClassifier(
        n_estimators=500, min_samples_leaf=2, class_weight="balanced",
        random_state=RANDOM_STATE, n_jobs=-1,
    )


def ranking_table(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Score and rank every column of ``X`` with each method (rank 1 = best).

    ``mean_rank`` averages the four supervised ranks; the table is sorted by
    it. ``redundant`` marks the unsupervised drops.
    """
    features = list(X.columns)
    Xs = build_preprocessor(features).fit_transform(X)

    f_stat, f_p = f_classif(Xs, y)
    # MI is scale-invariant; use the unscaled values so the ordinal rucc stays
    # integer-coded and is treated as discrete.
    discrete = [f in ORDINAL_FEATURES for f in features]
    X_raw = X.fillna(X.median())
    mi = mutual_info_classif(X_raw, y, discrete_features=discrete, random_state=RANDOM_STATE)

    rfe = RFE(logistic(), n_features_to_select=1).fit(Xs, y)
    rf = random_forest().fit(Xs, y)

    table = pd.DataFrame({
        "f_score": f_stat,
        "f_pvalue": f_p,
        "mutual_info": mi,
        "rf_importance": rf.feature_importances_,
        "rfe_rank": rfe.ranking_,
    }, index=pd.Index(features, name="feature"))
    table["f_rank"] = table["f_score"].rank(ascending=False, method="min").astype(int)
    table["mi_rank"] = table["mutual_info"].rank(ascending=False, method="min").astype(int)
    table["rf_rank"] = table["rf_importance"].rank(ascending=False, method="min").astype(int)
    rank_cols = ["f_rank", "mi_rank", "rfe_rank", "rf_rank"]
    table["mean_rank"] = table[rank_cols].mean(axis=1)
    table["redundant"] = table.index.isin(REDUNDANT_FEATURES)
    return table.sort_values("mean_rank")


def top_k(table: pd.DataFrame, k: int, rank_col: str = "mean_rank") -> list[str]:
    """The ``k`` best features by ``rank_col`` (ties broken by table order)."""
    return table.sort_values(rank_col, kind="stable").index[:k].tolist()


def _cv_summary(pipe: Pipeline, X: pd.DataFrame, y: pd.Series, groups: pd.Series) -> dict:
    res = cross_validate(pipe, X, y, groups=groups, cv=get_cv(), scoring=EVAL_SCORING, n_jobs=-1)
    out = {}
    for name in EVAL_SCORING:
        scores = res[f"test_{name}"]
        out[f"{name}_mean"] = scores.mean()
        out[f"{name}_std"] = scores.std()
    return out


def evaluate_feature_sets(
    feature_sets: Mapping[str, Sequence[str]],
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    models: Mapping[str, BaseEstimator] | None = None,
) -> pd.DataFrame:
    """Grouped-CV scores for each (feature set, model) pair.

    ``X`` must contain every feature named in ``feature_sets``. Returns one
    row per pair with the mean and std over the 5 folds.
    """
    if models is None:
        models = {"logreg": logistic(), "random_forest": random_forest()}
    rows = []
    for set_name, feats in feature_sets.items():
        for model_name, est in models.items():
            pipe = make_pipeline(clone(est), feats)
            rows.append({"feature_set": set_name, "n_features": len(feats), "model": model_name,
                         **_cv_summary(pipe, X, y, groups)})
    return pd.DataFrame(rows)


def selectkbest_curve(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    ks: Sequence[int] | None = None,
    estimator: BaseEstimator | None = None,
) -> pd.DataFrame:
    """CV score vs. number of features, with ``SelectKBest(f_classif)`` fit
    inside each training fold (no selection bias)."""
    if ks is None:
        ks = range(1, X.shape[1] + 1)
    if estimator is None:
        estimator = logistic()
    rows = []
    for k in ks:
        pipe = Pipeline([
            ("prep", build_preprocessor(list(X.columns))),
            ("select", SelectKBest(f_classif, k=k)),
            ("model", clone(estimator)),
        ])
        rows.append({"k": k, **_cv_summary(pipe, X, y, groups)})
    return pd.DataFrame(rows)


def rank_agreement(table: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlation between the methods' rankings."""
    return table[["f_rank", "mi_rank", "rfe_rank", "rf_rank"]].corr(method="spearman")


def format_scores(scores: pd.DataFrame, digits: int = 3) -> pd.DataFrame:
    """Collapse ``*_mean`` / ``*_std`` columns into ``"mean ± std"`` strings."""
    out = scores.drop(columns=[c for c in scores if c.endswith(("_mean", "_std"))]).copy()
    for name in EVAL_SCORING:
        m, s = scores[f"{name}_mean"], scores[f"{name}_std"]
        out[name] = [f"{a:.{digits}f} ± {b:.{digits}f}" for a, b in zip(m, s)]
    return out


__all__ = [
    "EVAL_SCORING", "evaluate_feature_sets", "format_scores", "logistic", "random_forest",
    "rank_agreement", "ranking_table", "selectkbest_curve", "top_k",
]
