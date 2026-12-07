"""Step 6.4: does extra model capacity help on 335 rows? (bias / variance)

Two diagnostics, both scored with the headline PR-AUC(D) on the shared
grouped folds (``get_cv()``):

* **Train-vs-CV gap** (``overfit_gaps``): for every tuned model, the mean
  PR-AUC(D) on the training folds next to the mean on the held-out
  counties. A large gap means the model fits county-specific noise
  (variance); a low score on both means it is too simple (bias).
* **Validation curves** (``validation_curves``): one capacity knob at a
  time, the others fixed at their tuned values: ``C`` for the linear SVM,
  ``C`` and ``gamma`` for the RBF SVM, ``alpha`` and the hidden-layer sizes
  for the MLP. Moving right on each x-axis gives the model more freedom
  (except ``alpha``, which is a penalty, so the axis is reversed).

``save_all`` writes ``outputs/figures/clf_capacity_curves.png`` and returns
the numbers for ``metrics.json["capacity"]``.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import cross_validate, validation_curve
from sklearn.pipeline import Pipeline

from src.config import FIGURES_DIR
from src.features.preprocess import SCORING, get_cv

METRIC = "pr_auc_d"
FIGURE = FIGURES_DIR / "clf_capacity_curves.png"

# (model, grid parameter, values, axis label, log x-axis, more capacity to the right)
CURVES = [
    ("svm_linear", "model__estimator__C", [1e-4, 1e-3, 0.01, 0.1, 1, 10, 100],
     "C (linear SVM)", True, True),
    ("svm_rbf", "model__estimator__C", [0.01, 0.1, 1, 10, 100, 1000],
     "C (RBF SVM)", True, True),
    ("svm_rbf", "model__estimator__gamma", [0.003, 0.01, 0.03, 0.1, 0.3, 1, 3],
     "gamma (RBF SVM)", True, True),
    ("mlp", "model__alpha", [1e-4, 1e-3, 0.01, 0.1, 1, 10, 100],
     "alpha, L2 penalty (MLP)", True, False),
    ("mlp", "model__hidden_layer_sizes", [(2,), (4,), (8,), (16,), (32,), (64,), (32, 16), (64, 32)],
     "hidden layers (MLP)", False, True),
]


def overfit_gaps(tuned: dict[str, Pipeline], X, y, groups, metric: str = METRIC) -> pd.DataFrame:
    """Mean train-fold and test-fold ``metric`` for each tuned pipeline (fixed hyperparameters)."""
    rows = {}
    for name, pipe in tuned.items():
        r = cross_validate(clone(pipe), X, y, groups=groups, cv=get_cv(),
                           scoring={metric: SCORING[metric]}, return_train_score=True, n_jobs=-1)
        tr, te = r[f"train_{metric}"].mean(), r[f"test_{metric}"].mean()
        rows[name] = {"train": float(tr), "cv": float(te), "gap": float(tr - te)}
    return pd.DataFrame(rows).T


def validation_curves(tuned: dict[str, Pipeline], X, y, groups, metric: str = METRIC) -> list[dict]:
    """Train and CV ``metric`` along each knob in ``CURVES`` (mean and SD over the 5 folds)."""
    out = []
    for model, param, values, label, log_x, more_right in CURVES:
        if model not in tuned:
            continue
        pipe = tuned[model]
        tr, te = validation_curve(clone(pipe), X, y, groups=groups, param_name=param, param_range=values,
                                  cv=get_cv(), scoring=SCORING[metric], n_jobs=-1)
        tuned_value = pipe.get_params()[param]
        out.append({
            "model": model, "param": param.removeprefix("model__").removeprefix("estimator__"),
            "label": label, "log_x": log_x, "more_capacity_to_the_right": more_right,
            "values": [list(v) if isinstance(v, tuple) else v for v in values],
            "tuned_value": list(tuned_value) if isinstance(tuned_value, tuple) else tuned_value,
            "train_mean": tr.mean(1).round(4).tolist(), "train_std": tr.std(1).round(4).tolist(),
            "cv_mean": te.mean(1).round(4).tolist(), "cv_std": te.std(1).round(4).tolist(),
        })
    return out


def _x(curve: dict) -> tuple[np.ndarray, list[str] | None]:
    """Numeric x positions, and tick labels for categorical knobs (hidden-layer sizes)."""
    v = curve["values"]
    if isinstance(v[0], list):
        return np.arange(len(v)), ["x".join(map(str, t)) for t in v]
    return np.asarray(v, dtype=float), None


def plot_curve(curve: dict, ax=None):
    ax = ax or plt.gca()
    x, ticks = _x(curve)
    for kind, color in (("train", "#969696"), ("cv", "#2171b5")):
        m, s = np.asarray(curve[f"{kind}_mean"]), np.asarray(curve[f"{kind}_std"])
        ax.plot(x, m, "o-", color=color, ms=3.5, label="training folds" if kind == "train" else "held-out counties")
        ax.fill_between(x, m - s, m + s, color=color, alpha=0.15, lw=0)
    tv = curve["tuned_value"]
    xt = curve["values"].index(tv) if ticks else tv
    ax.axvline(xt, color="black", ls=":", lw=1)
    if curve["log_x"]:
        ax.set_xscale("log")
    if ticks:
        ax.set_xticks(x, ticks, rotation=45, fontsize=7)
    if not curve["more_capacity_to_the_right"]:
        ax.invert_xaxis()
    ax.set(xlabel=curve["label"] + ("  (<- more penalty)" if not curve["more_capacity_to_the_right"] else ""),
           ylabel=METRIC, ylim=(0, 1.02))
    return ax


def plot_gaps(gaps: pd.DataFrame, labels: dict, ax=None):
    ax = ax or plt.gca()
    yy = np.arange(len(gaps))[::-1]
    ax.barh(yy + 0.2, gaps["train"], height=0.4, color="#969696", label="training folds")
    ax.barh(yy - 0.2, gaps["cv"], height=0.4, color="#2171b5", label="held-out counties")
    ax.set(yticks=yy, yticklabels=[labels[n] for n in gaps.index], xlim=(0, 1.02), xlabel=METRIC,
           title="Train vs CV (tuned models)")
    ax.tick_params(axis="y", labelsize=7)
    return ax


def save_all(out: dict) -> dict:
    """Compute both diagnostics, write the figure, return the ``metrics.json["capacity"]`` block."""
    X, y, groups, summary = out["X"], out["y"], out["groups"], out["summary"]
    tuned = {n: p for n, p in out["tuned"].items() if not summary[n]["baseline"]}
    labels = {n: s["label"] for n, s in summary.items()}

    gaps = overfit_gaps(tuned, X, y, groups)
    curves = validation_curves(tuned, X, y, groups)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for ax, c in zip(axes.flat, curves):
        plot_curve(c, ax)
        ax.set_title(labels[c["model"]], fontsize=10)
    plot_gaps(gaps, labels, axes.flat[len(curves)])
    axes.flat[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Capacity vs PR-AUC(D): training folds vs held-out counties "
                 "(band = ±1 SD over folds; dotted line = tuned value)")
    fig.tight_layout()
    fig.savefig(FIGURE, dpi=150)
    plt.close(fig)
    print(f"Wrote {FIGURE.name}")
    return {
        "metric": METRIC,
        "note": "mean over get_cv() folds; train = score on the training folds",
        "overfit_gaps": gaps.round(4).to_dict(orient="index"),
        "validation_curves": curves,
    }
