"""Steps 5.1, 5.2, 5.4, 5.6 and 6.1-6.3: tune the classifiers, compare them and save the final one.

Target: ``winner`` (1 = R, 0 = D), all five election years stacked (335 rows).
Every model is ``make_pipeline(estimator, MODEL_FEATURES)`` (shared imputer
and scaler, step 3.1) and is evaluated with ``get_cv()`` grouped by county
``fips`` (step 3.2), so a county's five years are never split between train
and test.

* **Tuning (5.1)**: ``GridSearchCV(cv=get_cv(), scoring=SCORING,
  refit="pr_auc_d")``. The headline score is PR-AUC for the minority class D
  (about 19% of rows); PR-AUC for R is about 0.98 for any model.
* **Honest scores**: the best grid score is optimistic, because the same
  folds choose the hyperparameters and score them. ``nested_cv`` repeats the
  whole grid search inside each outer training fold, and the model
  comparison and the final choice use the nested scores.
* **Baselines (5.2)**: always-R (``DummyClassifier``) and a logistic
  regression on the first 5 principal components only (the Phase 4 PCA,
  refit inside each training fold).
* **Class imbalance**: LR, the tree, the forest and the baselines use
  ``class_weight="balanced"``. XGBoost tunes ``scale_pos_weight`` (1 or
  #D/#R, which down-weights the R majority). ``GradientBoostingClassifier``
  has no class weights; the ranking metrics (PR-AUC, ROC-AUC) do not depend
  on the 0.5 threshold, but its threshold metrics lean towards R.
* **Extra models (Phase 6)**: a linear and an RBF support vector machine
  and a small multilayer perceptron go through exactly the same grid
  search, nested CV, seed check and holdout as the Phase 5 models
  (``extra_candidates``). ``src.models.capacity`` adds the train-vs-CV
  curves for the step 6.4 bias/variance discussion.
* **Seed robustness**: with 67 counties a single fold split is noisy, so
  the tuned models are also scored under 10 different ``get_cv`` seeds
  (``evaluate.seed_robustness``). This checks the ranking; it is not used to
  pick the model.
* **Temporal holdout (5.4)**: refit the tuned settings on 2008-2020 and
  score 2024, a whole election the model has never seen.
* **Final model (5.6)**: ``choose_final``, among the Phase 5 models only.
  The Phase 6 models are compared but not eligible (see ``choose_final``).

``python -m src.models.train`` runs everything and writes
``models/classifier.joblib``, ``outputs/metrics.json``, the ``pred_winner``
/ ``p_rep`` columns of ``outputs/county_results.csv``,
``outputs/shap_values.csv`` and the figures (``src.models.evaluate`` and
``src.models.interpret``).
"""

import json
import time
import warnings
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GridSearchCV, cross_val_predict, cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import MODELS_DIR, OUTPUTS_DIR, RANDOM_STATE
from src.features.build_features import FEATURES
from src.features.preprocess import (
    MODEL_FEATURES, SCORING, build_preprocessor, get_cv, load_modeling_data, make_pipeline,
)

CLASSIFIER_FILE = MODELS_DIR / "classifier.joblib"
METRICS_FILE = OUTPUTS_DIR / "metrics.json"
OOF_FILE = OUTPUTS_DIR / "oof_predictions.csv"

REFIT = "pr_auc_d"
HOLDOUT_YEAR = 2024
N_PCA_BASELINE = 5  # Phase 4: 5 PCs explain 86% of the variance

# Display names, in order of interpretability (most interpretable first).
# ``choose_final`` uses this order to break near-ties.
MODEL_LABELS = {
    "logreg": "Logistic regression",
    "tree": "Decision tree",
    "forest": "Random forest",
    "gboost": "Gradient boosting",
    "xgboost": "XGBoost",
    "voting": "Soft voting (LR + RF + GB)",
    # Phase 6 extension models (least interpretable, so last in the tie-break).
    "svm_linear": "SVM (linear kernel)",
    "svm_rbf": "SVM (RBF kernel)",
    "mlp": "MLP (neural network)",
}
EXTRA_MODELS = ("svm_linear", "svm_rbf", "mlp")
BASELINE_LABELS = {
    "majority": "Baseline: always R",
    "pca_logreg": "Baseline: LR on 5 PCs",
}


@dataclass
class Candidate:
    """A model to tune: its pipeline and its ``model__`` parameter grid."""

    name: str
    pipeline: Pipeline
    grid: dict = field(default_factory=dict)

    @property
    def label(self) -> str:
        return MODEL_LABELS.get(self.name) or BASELINE_LABELS[self.name]


def _logreg(**kw) -> LogisticRegression:
    # saga handles both l1_ratio = 0 (L2) and 1 (L1). sklearn 1.8 deprecated
    # ``penalty``; ``l1_ratio`` is the replacement.
    return LogisticRegression(class_weight="balanced", solver="saga", max_iter=20000,
                              random_state=RANDOM_STATE, **kw)


def rep_weight(y: pd.Series) -> float:
    """``scale_pos_weight`` that balances the classes: #D / #R."""
    return float((y == 0).sum() / (y == 1).sum())


def candidates(y: pd.Series) -> list[Candidate]:
    """The step 5.1 models and grids (the voting ensemble is built later from the tuned parts)."""
    spw = round(rep_weight(y), 3)
    return [
        Candidate("logreg", make_pipeline(_logreg(), MODEL_FEATURES), {
            "model__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10],
            "model__l1_ratio": [0.0, 1.0],  # 0 = L2 (ridge), 1 = L1 (lasso)
        }),
        Candidate("tree", make_pipeline(
            DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE), MODEL_FEATURES), {
            "model__max_depth": [2, 3, 4, 5],
            "model__min_samples_leaf": [1, 5, 10, 20],
        }),
        Candidate("forest", make_pipeline(
            RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                   random_state=RANDOM_STATE, n_jobs=-1), MODEL_FEATURES), {
            "model__max_depth": [3, 5, None],
            "model__max_features": ["sqrt", 0.5],
            "model__min_samples_leaf": [1, 3, 5],
        }),
        Candidate("gboost", make_pipeline(
            GradientBoostingClassifier(random_state=RANDOM_STATE), MODEL_FEATURES), {
            "model__learning_rate": [0.03, 0.1],
            "model__n_estimators": [100, 300],
            "model__max_depth": [2, 3],
        }),
        Candidate("xgboost", make_pipeline(
            XGBClassifier(random_state=RANDOM_STATE, n_jobs=1, eval_metric="logloss"), MODEL_FEATURES), {
            "model__learning_rate": [0.03, 0.1],
            "model__n_estimators": [100, 300],
            "model__max_depth": [2, 3],
            "model__scale_pos_weight": [1.0, spw],
        }),
    ]


def _svm(kernel: str) -> CalibratedClassifierCV:
    """Balanced SVC with Platt-scaled probabilities (step 6.1).

    sklearn 1.9 deprecated ``SVC(probability=True)``; its replacement,
    ``CalibratedClassifierCV(SVC(), ensemble=False)`` with the sigmoid
    method, is the same Platt scaling: one SVC fit on all training rows,
    and a sigmoid fit on out-of-fold decision values. The sigmoid's internal
    5-fold split is not grouped by county, but a sigmoid is monotonic, so it
    only changes the calibration of ``p_rep``, never the ranking that
    PR-AUC and ROC-AUC measure. Grid parameters are ``model__estimator__*``.
    """
    return CalibratedClassifierCV(
        SVC(kernel=kernel, class_weight="balanced", random_state=RANDOM_STATE),
        method="sigmoid", ensemble=False)


def _mlp(**kw) -> MLPClassifier:
    """Small MLP with early stopping (step 6.2).

    With about 270 training rows per fold, the default early stopping
    (10% validation split, stop after 10 epochs without improvement) halts
    after about 12 epochs, before the network has learned anything
    (PR-AUC(D) about 0.28, near always-R). A 20% validation split and a
    patience of 50 epochs let it train; it still stops long before
    ``max_iter``. ``MLPClassifier`` has no ``class_weight``, so, like
    gradient boosting, it is unweighted: the ranking metrics are
    unaffected, but at the 0.5 threshold it leans towards R.
    """
    return MLPClassifier(early_stopping=True, validation_fraction=0.2, n_iter_no_change=50,
                         max_iter=3000, random_state=RANDOM_STATE, **kw)


def extra_candidates() -> list[Candidate]:
    """Phase 6 models (steps 6.1-6.2). Same pipeline, CV and scoring as ``candidates``.

    * Linear SVM: ``C`` only. Large ``C`` = narrow margin, fewer
      training errors tolerated, more variance.
    * RBF SVM: ``C`` x ``gamma``. Large ``gamma`` = each county's kernel
      reaches only its nearest neighbours (wiggly boundary, overfits);
      ``1 / n_features`` (about 0.07) is sklearn's "scale" default.
    * MLP: one or two small hidden layers and an L2 ``alpha`` grid. Even
      ``(16,)`` has 15 x 16 + 16 + 17 = 273 weights, more than the ~270
      training rows per fold, so regularization and early stopping matter.
    """
    return [
        Candidate("svm_linear", make_pipeline(_svm("linear"), MODEL_FEATURES), {
            "model__estimator__C": [0.001, 0.01, 0.1, 1, 10],
        }),
        Candidate("svm_rbf", make_pipeline(_svm("rbf"), MODEL_FEATURES), {
            "model__estimator__C": [0.1, 1, 10, 100],
            "model__estimator__gamma": [0.01, 0.03, 0.1, 0.3],
        }),
        Candidate("mlp", make_pipeline(_mlp(), MODEL_FEATURES), {
            "model__hidden_layer_sizes": [(16,), (32,), (32, 16)],
            # alpha = 10 was in the first grid. It shrinks the weights so far
            # that the network outputs a near-constant p_rep (0.55-0.97 for
            # every county) whose ranking is worse than chance (PR-AUC(D)
            # 0.11), yet it won the inner search in 2 of 5 outer folds by
            # noise, dragging nested PR-AUC(D) to 0.60 ± 0.40. The capacity
            # curve (src.models.capacity) still plots alpha up to 100.
            "model__alpha": [0.001, 0.01, 0.1, 1],
        }),
    ]


def baselines() -> list[Candidate]:
    """Step 5.2. Not tuned: they set the floor the real models must beat."""
    pca_lr = Pipeline([
        ("prep", build_preprocessor(FEATURES)),
        ("pca", PCA(N_PCA_BASELINE, random_state=RANDOM_STATE)),
        ("model", _logreg(C=1.0)),
    ])
    return [
        Candidate("majority", make_pipeline(DummyClassifier(strategy="most_frequent"), MODEL_FEATURES)),
        Candidate("pca_logreg", pca_lr),
    ]


VOTING_NOTE = ("components use hyperparameters tuned on all rows, so its nested_cv "
               "score is slightly optimistic compared with the other models")


def voting(tuned: dict[str, Pipeline]) -> Candidate:
    """Optional 5.1 ensemble: soft vote of the tuned LR, RF and GB models.

    It has no grid of its own. Its parts keep the hyperparameters chosen on
    all 335 rows (``VOTING_NOTE``).
    """
    est = VotingClassifier([(n, clone(tuned[n]["model"])) for n in ("logreg", "forest", "gboost")],
                           voting="soft")
    return Candidate("voting", make_pipeline(est, MODEL_FEATURES))


def _search(c: Candidate) -> BaseEstimator:
    """The estimator ``cross_validate`` sees: a grid search, or the bare pipeline if there is no grid."""
    if not c.grid:
        return clone(c.pipeline)
    return GridSearchCV(clone(c.pipeline), c.grid, cv=get_cv(), scoring=SCORING, refit=REFIT, n_jobs=-1)


def tune(c: Candidate, X, y, groups) -> tuple[Pipeline, dict, dict]:
    """Grid-search ``c`` on all rows. Returns ``(best pipeline, best params, grid CV scores)``.

    The grid CV scores are the mean/std over the 5 folds for the best
    parameters. They are optimistic (see ``nested_cv``).
    """
    if not c.grid:
        res = cross_validate(clone(c.pipeline), X, y, groups=groups, cv=get_cv(), scoring=SCORING)
        scores = {m: _ms(res[f"test_{m}"]) for m in SCORING}
        return clone(c.pipeline).fit(X, y), {}, scores
    gs = _search(c).fit(X, y, groups=groups)
    i = gs.best_index_
    r = gs.cv_results_
    scores = {m: {"mean": float(r[f"mean_test_{m}"][i]), "std": float(r[f"std_test_{m}"][i])}
              for m in SCORING}
    params = {k.removeprefix("model__").removeprefix("estimator__"): _jsonable(v)
              for k, v in gs.best_params_.items()}
    return gs.best_estimator_, params, scores


def nested_cv(c: Candidate, X, y, groups) -> dict:
    """Outer ``get_cv()`` folds; the grid search runs again inside each training fold.

    ``params={"groups": ...}`` passes each outer training fold's ``fips`` to
    the inner ``GridSearchCV.fit`` so the inner folds are grouped too.
    """
    est = _search(c)
    params = {"groups": groups} if c.grid else None
    res = cross_validate(est, X, y, groups=groups, cv=get_cv(), scoring=SCORING, params=params)
    return {m: _ms(res[f"test_{m}"]) for m in SCORING}


def oof_proba(pipe: Pipeline, X, y, groups) -> np.ndarray:
    """Out-of-fold P(R) for every row with fixed (already tuned) hyperparameters."""
    return cross_val_predict(clone(pipe), X, y, groups=groups, cv=get_cv(), method="predict_proba")[:, 1]


def temporal_holdout(pipe: Pipeline, X, y, df) -> tuple[dict, np.ndarray]:
    """Step 5.4: refit on 2008-2020, score the 2024 rows. Returns ``(scores, p_rep_2024)``."""
    from src.models.evaluate import score_predictions

    train, test = df["year"] < HOLDOUT_YEAR, df["year"] == HOLDOUT_YEAR
    model = clone(pipe).fit(X[train], y[train])
    p = model.predict_proba(X[test])[:, 1]
    return score_predictions(y[test], p), p


def choose_final(summary: dict[str, dict], metric: str = REFIT, include_extra: bool = False) -> str:
    """Step 5.6: the most interpretable model within one standard error of the best.

    ``summary[name]["nested_cv"][metric]`` holds the nested-CV mean and std
    over 5 outer folds. Models whose mean is within one standard error
    (std / sqrt(5)) of the best are treated as tied, and the first one in
    ``MODEL_LABELS`` order (LR, tree, forest, boosting, ensemble, SVMs,
    MLP) wins. This is the "one-standard-error rule": with 67 counties,
    smaller differences are noise.

    The Phase 6 models (``EXTRA_MODELS``) are left out unless
    ``include_extra``. Phase 6 asks whether extra capacity helps; it should
    not silently swap the model the app was built on. With them included,
    the linear SVM's seed-42 nested score (0.862 ± 0.082) raises the
    cut-off to 0.825, just above LR (0.818), and the rule would pick the
    ensemble, even though over 10 fold seeds both SVMs rank below LR and
    the ensemble. ``metrics.json`` records that counterfactual.
    """
    eligible = [n for n in MODEL_LABELS if include_extra or n not in EXTRA_MODELS]
    scores = {n: summary[n]["nested_cv"][metric] for n in eligible if n in summary}
    best = max(scores, key=lambda n: scores[n]["mean"])
    se = scores[best]["std"] / np.sqrt(get_cv().get_n_splits())
    tied = [n for n in eligible if n in scores and scores[n]["mean"] >= scores[best]["mean"] - se]
    return tied[0]


def _ms(a) -> dict:
    a = np.asarray(a, dtype=float)
    return {"mean": float(a.mean()), "std": float(a.std())}


def _jsonable(v):
    if isinstance(v, tuple):  # MLP hidden_layer_sizes
        return list(v)
    return v.item() if isinstance(v, np.generic) else v


def run(verbose: bool = True) -> dict:
    """Tune, score and compare every model. Returns everything ``main`` saves."""
    X, y, groups, df = load_modeling_data()
    log = print if verbose else (lambda *a, **k: None)

    summary, tuned, oof, holdout_p = {}, {}, {}, {}
    todo = candidates(y) + extra_candidates() + baselines()
    i = 0
    while i < len(todo):
        c = todo[i]
        t = time.time()
        with warnings.catch_warnings():
            # A constant DummyClassifier has no D predictions: precision for
            # D is undefined in some folds. That is expected for a baseline.
            warnings.simplefilter("ignore", category=UserWarning)
            best, params, grid_scores = tune(c, X, y, groups)
            nested = nested_cv(c, X, y, groups)
            tuned[c.name] = best
            oof[c.name] = oof_proba(best, X, y, groups)
            holdout, holdout_p[c.name] = temporal_holdout(best, X, y, df)
        summary[c.name] = {
            "label": c.label,
            "baseline": c.name in BASELINE_LABELS,
            "best_params": params,
            "grid_cv": grid_scores,
            "nested_cv": nested,
            "temporal_holdout": holdout,
        }
        if c.name == "voting":
            summary[c.name]["note"] = VOTING_NOTE
        log(f"{c.label:<28} nested PR-AUC(D) {nested[REFIT]['mean']:.3f} ± {nested[REFIT]['std']:.3f}"
            f"   2024 holdout {holdout[REFIT]:.3f}   ({time.time() - t:.0f}s)  {params}")
        # The ensemble needs the tuned LR, RF and GB, so add it once they exist.
        if c.name == "xgboost":
            todo.insert(i + 1, voting(tuned))
        i += 1

    from src.models.evaluate import seed_robustness

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        robust = seed_robustness(tuned, X, y, groups)
    for name, row in robust.iterrows():
        summary[name]["seed_robustness"] = {REFIT: row.to_dict()}
    log("\nPR-AUC(D) over 10 CV seeds (tuned params fixed):")
    log(robust.sort_values("mean", ascending=False).round(3).to_string())

    final = choose_final(summary)
    final_with_extra = choose_final(summary, include_extra=True)
    log(f"\nFinal model: {MODEL_LABELS[final]}"
        f"  (with the Phase 6 models eligible: {MODEL_LABELS[final_with_extra]})")
    return {"X": X, "y": y, "groups": groups, "df": df, "summary": summary, "tuned": tuned,
            "oof": oof, "holdout_p": holdout_p, "final": final, "final_with_extra": final_with_extra}


def main() -> None:
    from src.analysis.results import update_county_results
    from src.models import capacity, evaluate, interpret

    out = run()
    X, y, df, final = out["X"], out["y"], out["df"], out["final"]
    model = out["tuned"][final]  # refit on all 335 rows by the grid search (5.6)

    CLASSIFIER_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, CLASSIFIER_FILE)
    print(f"Wrote {CLASSIFIER_FILE}")

    # Predictions for county_results.csv are out-of-fold (each county is
    # predicted by a model that never saw any of its years), so Phase 9's
    # "confident but wrong" outliers are not hidden by memorisation.
    p_rep = out["oof"][final]
    update_county_results(pd.DataFrame({
        "fips": df["fips"], "year": df["year"],
        "pred_winner": np.where(p_rep >= 0.5, "R", "D"),
        "p_rep": p_rep.round(4),
    }))
    oof = df[["fips", "county", "year", "winner"]].assign(**{n: p.round(4) for n, p in out["oof"].items()})
    oof.to_csv(OOF_FILE, index=False)
    print(f"Wrote county_results.csv predictions and {OOF_FILE.name}")

    evaluate.save_figures(out)
    shap_meta = interpret.save_all(out)
    metrics = evaluate.build_metrics(out)
    metrics["shap"] = shap_meta
    metrics["capacity"] = capacity.save_all(out)
    METRICS_FILE.write_text(json.dumps(metrics, indent=2))
    print(f"Wrote {METRICS_FILE}")


if __name__ == "__main__":
    main()
