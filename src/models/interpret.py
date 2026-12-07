"""Step 5.5: interpreting the classifiers.

* **LR coefficients**: the features are standardized inside the pipeline,
  so each coefficient is the change in log-odds of an R win for a
  one-standard-deviation increase in that feature, holding the others fixed.
  Positive = pushes towards R. With L1 some are exactly 0 (dropped).
* **Shallow decision tree**: ``plot_tree`` of a depth-3 balanced tree as
  human-readable rules. The plotted thresholds are converted back from
  z-scores to the original units, so the rules read e.g.
  "pct_bachelors <= 27.1".
* **SHAP**: ``shap_values`` explains any fitted pipeline in the
  preprocessed (z-score) space. Tree models use ``TreeExplainer``, LR uses
  ``LinearExplainer`` and anything else falls back to the permutation
  explainer. ``outputs/shap_values.csv`` explains the saved
  ``classifier.joblib`` (what the app shows); the summary plot is drawn for
  the best tree model, as the plan asks, and also for the final model if it
  is different.

SHAP values are in the model's raw output units: log-odds of R for LR and
the boosting models, probability of R for the random forest and the tree.
For every row, ``base_value + sum(SHAP values)`` equals that raw output.
"""

import copy
import re

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree
from xgboost import XGBClassifier

from src.config import FIGURES_DIR, OUTPUTS_DIR, RANDOM_STATE
from src.features.preprocess import MODEL_FEATURES, make_pipeline

SHAP_FILE = OUTPUTS_DIR / "shap_values.csv"
COEF_FILE = OUTPUTS_DIR / "logreg_coefficients.csv"
TREE_MODELS = ("tree", "forest", "gboost", "xgboost")
RULES_DEPTH = 3


def logreg_coefficients(pipe: Pipeline) -> pd.DataFrame:
    """Standardized LR coefficients, sorted by size (positive = towards R)."""
    model = pipe["model"]
    coef = pd.Series(model.coef_[0], index=pipe["prep"].get_feature_names_out(), name="coef")
    out = coef.to_frame()
    out["odds_ratio_per_sd"] = np.exp(coef)
    out["direction"] = np.where(coef > 0, "R", np.where(coef < 0, "D", "dropped (L1)"))
    return out.reindex(coef.abs().sort_values(ascending=False).index)


def plot_coefficients(coefs: pd.DataFrame, ax=None):
    ax = ax or plt.gca()
    c = coefs["coef"].iloc[::-1]
    ax.barh(c.index, c, color=np.where(c > 0, "#b2182b", "#2166ac"))
    ax.axvline(0, color="black", lw=0.8)
    ax.set(xlabel="coefficient (log-odds of R per 1 SD)", title="Logistic regression coefficients")
    return ax


def rules_tree(X: pd.DataFrame, y: pd.Series, depth: int = RULES_DEPTH) -> Pipeline:
    """A shallow balanced tree for the rule plot (fit on all rows; descriptive only)."""
    tree = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=5, class_weight="balanced",
                                  random_state=RANDOM_STATE)
    return make_pipeline(tree, MODEL_FEATURES).fit(X, y)


def _unscale_thresholds(pipe: Pipeline) -> DecisionTreeClassifier:
    """A copy of the tree whose split thresholds are in the original feature units.

    The scaler is linear and increasing, so ``z <= t`` is the same split as
    ``x <= t * sd + mean``. Only the stored thresholds change.
    """
    tree = pipe["model"]
    names = list(pipe["prep"].get_feature_names_out())
    scale = {}
    for _, trans, cols in pipe["prep"].transformers_:
        if trans == "drop":
            continue
        sc = trans["scale"]
        for c, m, s in zip(cols, sc.mean_, sc.scale_):
            scale[c] = (m, s)
    t = copy.deepcopy(tree)
    thr = t.tree_.threshold  # a writable view of the node array
    for node, f in enumerate(t.tree_.feature):
        if f >= 0:
            m, s = scale[names[f]]
            thr[node] = thr[node] * s + m
    return t


def plot_rules(pipe: Pipeline, ax=None):
    """``plot_tree`` with party colours (D blue, R red; paler = less pure node)."""
    ax = ax or plt.gca()
    tree = _unscale_thresholds(pipe)
    nodes = plot_tree(tree, feature_names=list(pipe["prep"].get_feature_names_out()),
                      class_names=["D", "R"], filled=True, rounded=True, impurity=False,
                      proportion=False, fontsize=8, precision=1, ax=ax)
    # Colour each node box from its own "value = [d, r]" line (the returned
    # annotations also include the True/False edge labels).
    party = {0: np.array(mcolors.to_rgb("#2166ac")), 1: np.array(mcolors.to_rgb("#b2182b"))}
    for ann in nodes:
        m = re.search(r"value = \[([\d.]+), ([\d.]+)\]", ann.get_text())
        if not m:
            continue
        value = np.array([float(m[1]), float(m[2])])
        share = value / value.sum()
        k = int(share.argmax())
        alpha = (share[k] - 0.5) * 2  # 0 at a 50/50 node, 1 when pure
        color = 1 - alpha * 0.75 * (1 - party[k])
        ann.set_bbox({"boxstyle": "round", "fc": tuple(color), "ec": "black"})
    return ax


def shap_values(pipe: Pipeline, X: pd.DataFrame) -> tuple[pd.DataFrame, float, str]:
    """SHAP values for P(R) (class 1). Returns ``(values, base value, units)``."""
    Xt = pipe[:-1].transform(X)
    model = pipe[-1]
    if isinstance(model, (DecisionTreeClassifier, RandomForestClassifier)):
        ex = shap.TreeExplainer(model)
        sv = np.asarray(ex.shap_values(Xt))
        sv = sv[..., 1] if sv.ndim == 3 else sv
        base = np.atleast_1d(ex.expected_value)[-1]
        units = "probability of R"
    elif isinstance(model, (GradientBoostingClassifier, XGBClassifier)):
        ex = shap.TreeExplainer(model)
        sv = np.asarray(ex.shap_values(Xt))
        base = np.atleast_1d(ex.expected_value)[-1]
        units = "log-odds of R"
    elif isinstance(model, LogisticRegression):
        ex = shap.LinearExplainer(model, shap.maskers.Independent(Xt, max_samples=len(Xt)))
        sv = np.asarray(ex.shap_values(Xt))
        base = np.atleast_1d(ex.expected_value)[-1]
        units = "log-odds of R"
    else:
        ex = shap.Explainer(lambda a: model.predict_proba(pd.DataFrame(a, columns=Xt.columns))[:, 1],
                            shap.maskers.Independent(Xt, max_samples=100), seed=RANDOM_STATE)
        e = ex(Xt)
        sv, base = e.values, float(np.mean(e.base_values))
        units = "probability of R"
    return pd.DataFrame(sv, columns=Xt.columns, index=X.index), float(base), units


def best_tree_model(summary: dict, metric: str = "pr_auc_d") -> str:
    return max((n for n in TREE_MODELS if n in summary),
               key=lambda n: summary[n]["nested_cv"][metric]["mean"])


def _summary_plot(pipe: Pipeline, X: pd.DataFrame, title: str, path) -> None:
    sv, _, units = shap_values(pipe, X)
    shap.summary_plot(sv.to_numpy(), pipe[:-1].transform(X), show=False, max_display=15)
    fig = plt.gcf()
    fig.suptitle(f"{title}: SHAP values ({units}; positive = towards R)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_all(out: dict) -> dict:
    """Write the step 5.5 tables and figures. Returns SHAP metadata for ``metrics.json``."""
    from src.models.train import MODEL_LABELS

    X, y, df, tuned, summary, final = out["X"], out["y"], out["df"], out["tuned"], out["summary"], out["final"]
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    coefs = logreg_coefficients(tuned["logreg"])
    coefs.round(4).to_csv(COEF_FILE)
    fig, ax = plt.subplots(figsize=(7, 5))
    plot_coefficients(coefs, ax)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "clf_logreg_coefficients.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(16, 7))
    plot_rules(rules_tree(X, y), ax)
    ax.set_title(f"Depth-{RULES_DEPTH} decision tree (balanced; thresholds in original units)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "clf_decision_tree.png", dpi=150)
    plt.close(fig)

    best_tree = best_tree_model(summary)
    _summary_plot(tuned[best_tree], X, MODEL_LABELS[best_tree], FIGURES_DIR / "clf_shap_summary_tree.png")
    if final != best_tree:
        _summary_plot(tuned[final], X, MODEL_LABELS[final], FIGURES_DIR / "clf_shap_summary_final.png")

    sv, base, units = shap_values(tuned[final], X)
    sv.round(5).pipe(lambda s: pd.concat([df[["fips", "year"]], s], axis=1)).to_csv(SHAP_FILE, index=False)
    print(f"Wrote {COEF_FILE.name}, {SHAP_FILE.name} and the clf_* interpretation figures")
    return {"model": final, "units": units, "base_value": base, "best_tree_model": best_tree,
            "note": "base_value + row sum of SHAP values = the model's raw output for that row"}
