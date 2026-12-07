"""Steps 3.1-3.2: the shared preprocessing pipeline and cross-validation splitter,
plus the step 3.3 classifier feature set (``MODEL_FEATURES``).

Every model in Phases 4-9 is built with ``make_pipeline`` and evaluated with
``get_cv``, so preprocessing and fold assignment are identical everywhere:

* ``build_preprocessor``: a ``ColumnTransformer`` that imputes and scales.
  Numeric features get ``SimpleImputer(median)`` -> ``StandardScaler``. The
  ordinal ``rucc`` (1-9) gets ``SimpleImputer(most_frequent)`` ->
  ``StandardScaler``: its codes are evenly spaced steps along an urban-rural
  scale, so scaling it like a number is reasonable, and it keeps distance-
  and penalty-based models (LR, SVM, K-means, MLP) from weighting it
  differently from the other features. Trees are unaffected by scaling.
  The dataset has no missing values today (``tests/test_dataset.py``); the
  imputers make the pipeline safe for the app's what-if inputs and future
  data.
* ``make_pipeline``: ``Pipeline([("prep", preprocessor), ("model", estimator)])``.
  Because preprocessing lives inside the pipeline, the imputer medians and
  scaler means are learned on each training fold only (no test-fold leakage),
  and the saved ``.joblib`` takes a raw feature DataFrame.
* ``get_cv``: ``StratifiedGroupKFold(5)`` grouped by county ``fips``, so a
  county's five election years are always in the same fold. Without grouping,
  a model could "recognise" a county from its other years, because county
  features change slowly, and CV scores would be too optimistic.

``SCORING`` is the shared metric set. Its headline score, ``pr_auc_d``, is
PR-AUC for the minority class (D) because PR-AUC for R saturates near 1.

Optional ``log1p_features`` applies ``log1p`` before scaling. The EDA found
the minority shares (``LOG1P_CANDIDATES``) still right-skewed; the Phase 3.3
notebook tests whether logging them helps the linear model.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, make_scorer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.config import RANDOM_STATE
from src.data.build_dataset import OUT_FILE
from src.features.build_features import FEATURES, ORDINAL_FEATURES, REDUCED_FEATURES

N_SPLITS = 5

# Step 3.3 decision: the classifier input set (Phases 5, 6, 9 and the app's
# what-if page). It is the 15-feature unsupervised drop set: it scored best
# for both logistic regression and random forest, averaged over 10 CV fold
# seeds, and it removes the collinear pairs that make LR coefficients
# unstable. See notebooks/02_feature_selection.ipynb. PCA/K-means (Phase 4)
# may still use all 18 ``FEATURES``.
MODEL_FEATURES = list(REDUCED_FEATURES)

TARGET = "winner"
# The target is encoded 1 = Republican win (the ~81% majority), so
# ``predict_proba[:, 1]`` is ``p_rep`` in ``county_results.csv``.
POSITIVE_CLASS = "R"
GROUP = "fips"

# PR-AUC with D (label 0, the ~19% minority) as the positive class. With R as
# the positive class, average precision sits near 0.99 for any reasonable
# model and cannot separate them; finding the D counties is the hard part.
# ``y`` stays 1 = R so ``predict_proba[:, 1]`` is ``p_rep`` (hand-off contract).
#
# Do NOT write this as ``make_scorer(average_precision_score, pos_label=0)``.
# In a multi-metric ``cross_validate`` / ``GridSearchCV``, sklearn caches
# ``predict_proba`` output by method name only, ignoring ``pos_label``. The
# first scorer to run then hands its column to all the others, and a
# ``pos_label=0`` scorer silently inverts ROC-AUC for every model scored via
# predict_proba (seen with sklearn 1.9.1: RF ROC-AUC 0.93 -> 0.07). This
# version reads the standard R column and flips it inside the metric.
def _average_precision_d(y_true, p_rep):
    """Average precision for D (label 0), given P(R)."""
    return average_precision_score(1 - np.asarray(y_true), 1 - np.asarray(p_rep))


PR_AUC_D = make_scorer(_average_precision_d, response_method="predict_proba")

# Shared CV metrics (``cross_validate(scoring=SCORING)``). Phase 5 refits on
# "pr_auc_d"; the plan's PR-AUC (step 5.1) means this D-side score. f1,
# precision and recall use sklearn's default positive label (1 = R).
SCORING = {
    "pr_auc_d": PR_AUC_D,
    "pr_auc_r": "average_precision",
    "roc_auc": "roc_auc",
    "balanced_accuracy": "balanced_accuracy",
    "accuracy": "accuracy",
    "f1": "f1",
    "precision": "precision",
    "recall": "recall",
}

# Right-skewed shares from the EDA (skew 2-4): candidates for a log1p variant.
LOG1P_CANDIDATES = ["pct_black", "pct_hispanic", "pct_foreign_born"]


def load_modeling_data(
    features: Sequence[str] = FEATURES,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    """Load ``pa_county_year.csv`` and split it for modeling.

    Returns ``(X, y, groups, df)``: the feature columns, the binary target
    (1 = R won), the county ``fips`` for grouped CV, and the full table (for
    ids, years and display columns). Rows are in the file's order.
    """
    df = pd.read_csv(OUT_FILE, dtype={GROUP: str})
    X = df[list(features)]
    y = (df[TARGET] == POSITIVE_CLASS).astype(int).rename("rep_win")
    return X, y, df[GROUP], df


def build_preprocessor(
    features: Sequence[str] = FEATURES,
    log1p_features: Sequence[str] = (),
) -> ColumnTransformer:
    """Impute and scale ``features`` (step 3.1).

    Columns not in ``features`` are dropped, so the fitted pipeline accepts
    the whole dataset table as well as a feature-only frame. Output keeps the
    input column names (as a DataFrame), so downstream steps such as RFE,
    tree importances and SHAP can report features by name.
    """
    features = list(features)
    unknown = set(log1p_features) - set(features)
    if unknown:
        raise ValueError(f"log1p_features not in features: {sorted(unknown)}")

    ordinal = [f for f in features if f in ORDINAL_FEATURES]
    logged = [f for f in features if f in log1p_features]
    numeric = [f for f in features if f not in ordinal and f not in logged]

    def steps(impute: str, log: bool = False) -> Pipeline:
        out = [("impute", SimpleImputer(strategy=impute))]
        if log:
            out.append(("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")))
        out.append(("scale", StandardScaler()))
        return Pipeline(out)

    transformers = []
    if numeric:
        transformers.append(("num", steps("median"), numeric))
    if logged:
        transformers.append(("log", steps("median", log=True), logged))
    if ordinal:
        transformers.append(("ord", steps("most_frequent"), ordinal))

    prep = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
    return prep.set_output(transform="pandas")


def make_pipeline(
    estimator: BaseEstimator,
    features: Sequence[str] = FEATURES,
    log1p_features: Sequence[str] = (),
) -> Pipeline:
    """Wrap ``estimator`` in the shared preprocessing (step 3.1).

    Grid-search parameters are addressed as ``model__<param>``.
    """
    return Pipeline([
        ("prep", build_preprocessor(features, log1p_features)),
        ("model", estimator),
    ])


def get_cv(n_splits: int = N_SPLITS, random_state: int = RANDOM_STATE) -> StratifiedGroupKFold:
    """The one CV splitter used by every model (step 3.2).

    Pass ``groups=fips`` to ``split`` / ``cross_validate`` / ``GridSearchCV.fit``
    so that no county is in both the training and test folds. Shuffling with
    a fixed seed makes the folds reproducible while balancing the D/R ratio
    across folds. Keep the default ``random_state``; other seeds are only for
    checking how much a result depends on the fold assignment.
    """
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
