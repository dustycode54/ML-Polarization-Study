"""Step 5.3: metrics, curves and figures for the classifier comparison.

Two kinds of numbers come out of ``src.models.train.run``:

* **Per-fold CV scores** (``grid_cv``, ``nested_cv``): mean ± std over the
  5 grouped folds, from sklearn's scorers (``SCORING``).
* **Out-of-fold predictions** (``oof``): every county-year predicted by a
  model that never saw that county. They are pooled into one ROC curve, one
  PR curve and one confusion matrix per model. Pooled numbers can differ
  slightly from the per-fold means.

Precision / recall / F1 use R (1) as the positive class, as in ``SCORING``;
``recall_d`` and ``precision_d`` are added here for the minority class.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, precision_recall_curve, precision_score, recall_score,
    roc_auc_score, roc_curve,
)

from src.config import FIGURES_DIR
from src.features.preprocess import SCORING

THRESHOLD = 0.5
CURVE_POINTS = 60  # points kept per curve in metrics.json (enough to redraw it in the app)
PARTY = {"D": "#2166ac", "R": "#b2182b"}


def score_predictions(y_true, p_rep, threshold: float = THRESHOLD) -> dict:
    """The ``SCORING`` metrics (plus D-side precision/recall) from P(R)."""
    y = np.asarray(y_true)
    p = np.asarray(p_rep)
    pred = (p >= threshold).astype(int)
    out = {
        "pr_auc_d": average_precision_score(1 - y, 1 - p),
        "pr_auc_r": average_precision_score(y, p),
        "roc_auc": roc_auc_score(y, p),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "accuracy": accuracy_score(y, pred),
        "f1": f1_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "precision_d": precision_score(1 - y, 1 - pred, zero_division=0),
        "recall_d": recall_score(1 - y, 1 - pred, zero_division=0),
    }
    assert set(SCORING) <= set(out)
    return {k: float(v) for k, v in out.items()}


def seed_robustness(pipes: dict, X, y, groups, seeds=range(10), metric: str = "pr_auc_d") -> pd.DataFrame:
    """Per-fold-mean ``metric`` for each tuned pipeline under ``len(seeds)`` different fold assignments.

    With only 67 counties (13 ever D), a single 5-fold split is noisy: one
    unlucky fold can move a model's score by 0.05 or more. Re-running CV
    with other ``get_cv`` seeds (hyperparameters fixed) shows whether the
    ranking holds. Returns one row per model: mean and SD over seeds.
    """
    from sklearn.base import clone
    from sklearn.model_selection import cross_validate

    from src.features.preprocess import get_cv

    rows = {}
    for name, pipe in pipes.items():
        s = [cross_validate(clone(pipe), X, y, groups=groups, cv=get_cv(random_state=seed),
                            scoring={metric: SCORING[metric]}, n_jobs=-1)[f"test_{metric}"].mean()
             for seed in seeds]
        rows[name] = {"mean": float(np.mean(s)), "sd_over_seeds": float(np.std(s)), "n_seeds": len(s)}
    return pd.DataFrame(rows).T


def _thin(*arrays, n: int = CURVE_POINTS) -> list[list[float]]:
    idx = np.unique(np.linspace(0, len(arrays[0]) - 1, n).round().astype(int))
    return [np.round(a[idx], 4).tolist() for a in arrays]


def curves(y_true, p_rep) -> dict:
    """ROC (R positive) and PR (D positive) curve points, thinned for JSON."""
    y, p = np.asarray(y_true), np.asarray(p_rep)
    fpr, tpr, _ = roc_curve(y, p)
    prec, rec, _ = precision_recall_curve(1 - y, 1 - p)
    fpr, tpr = _thin(fpr, tpr)
    rec, prec = _thin(rec, prec)
    return {"roc": {"fpr": fpr, "tpr": tpr}, "pr_d": {"recall": rec, "precision": prec}}


def build_metrics(out: dict) -> dict:
    """The ``outputs/metrics.json`` payload (hand-off contract, B -> C)."""
    from src.models.train import HOLDOUT_YEAR, MODEL_LABELS, REFIT

    y = out["y"]
    models = {}
    for name, s in out["summary"].items():
        p = out["oof"][name]
        cm = confusion_matrix(y, (p >= THRESHOLD).astype(int), labels=[0, 1])
        models[name] = {
            **s,
            "oof": score_predictions(y, p),
            "confusion_matrix_oof": {"labels": ["D", "R"], "matrix": cm.tolist()},
            "curves_oof": curves(y, p),
        }
    return {
        "target": "winner (1 = R, 0 = D); p_rep = predict_proba[:, 1]",
        "n_rows": int(len(y)),
        "n_d": int((y == 0).sum()),
        "cv": "StratifiedGroupKFold(5, shuffle, random_state=42) grouped by fips",
        "headline_metric": REFIT,
        "headline_metric_note": "PR-AUC (average precision) with D as the positive class",
        "threshold": THRESHOLD,
        "temporal_holdout": f"train 2008-{HOLDOUT_YEAR - 4}, test {HOLDOUT_YEAR}",
        "score_kinds": {
            "grid_cv": "best grid-search score (optimistic: same folds tune and score)",
            "nested_cv": "grid search re-run inside each outer training fold (honest)",
            "oof": "pooled out-of-fold predictions with the tuned hyperparameters",
            "temporal_holdout": f"fit on earlier years, scored on {HOLDOUT_YEAR}",
        },
        "final_model": out["final"],
        "final_model_label": MODEL_LABELS[out["final"]],
        "final_model_rule": ("most interpretable Phase 5 model within 1 SE of the best nested "
                             "PR-AUC(D); Phase 6 models (SVM, MLP) are compared but not eligible"),
        "final_model_if_extra_eligible": out.get("final_with_extra", out["final"]),
        "models": models,
    }


def comparison_table(summary: dict, kind: str = "nested_cv",
                     metrics=("pr_auc_d", "roc_auc", "balanced_accuracy", "accuracy", "f1")) -> pd.DataFrame:
    """One row per model, ``mean ± std`` columns for ``kind`` plus the 2024 holdout PR-AUC(D)."""
    rows = {}
    for name, s in summary.items():
        row = {m: f"{s[kind][m]['mean']:.3f} ± {s[kind][m]['std']:.3f}" for m in metrics}
        if "seed_robustness" in s:
            r = s["seed_robustness"]["pr_auc_d"]
            row["pr_auc_d_10_seeds"] = f"{r['mean']:.3f} ± {r['sd_over_seeds']:.3f}"
        row["holdout_2024_pr_auc_d"] = round(s["temporal_holdout"]["pr_auc_d"], 3)
        rows[s["label"]] = row
    return pd.DataFrame(rows).T


def plot_comparison(summary: dict, metric: str = "pr_auc_d", ax=None):
    """Nested-CV mean ± std (bars) and the 2024 holdout score (dots) per model."""
    ax = ax or plt.gca()
    names = list(summary)
    labels = [summary[n]["label"] for n in names]
    m = [summary[n]["nested_cv"][metric]["mean"] for n in names]
    s = [summary[n]["nested_cv"][metric]["std"] for n in names]
    h = [summary[n]["temporal_holdout"][metric] for n in names]
    yy = np.arange(len(names))[::-1]
    colors = ["#bdbdbd" if summary[n]["baseline"] else "#4292c6" for n in names]
    ax.barh(yy, m, xerr=s, color=colors, capsize=3, label="nested CV (mean ± sd)")
    ax.scatter(h, yy, color="black", zorder=3, marker="D", s=22, label="2024 holdout")
    if all("seed_robustness" in summary[n] for n in names):
        r = [summary[n]["seed_robustness"][metric]["mean"] for n in names]
        ax.scatter(r, yy, color="#fd8d3c", zorder=3, marker="|", s=250, lw=2.5,
                   label="mean over 10 CV seeds")
    ax.set(yticks=yy, yticklabels=labels, xlim=(0, 1.02), xlabel=metric)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8, frameon=False)
    return ax


def plot_roc(y, oof: dict, labels: dict, ax=None):
    ax = ax or plt.gca()
    for name, p in oof.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, label=f"{labels[name]} ({roc_auc_score(y, p):.3f})",
                ls="--" if name in ("majority", "pca_logreg") else "-")
    ax.plot([0, 1], [0, 1], color="grey", lw=0.8, ls=":")
    ax.set(xlabel="false positive rate (D counties called R)", ylabel="true positive rate (R)",
           title="ROC (out-of-fold)")
    ax.legend(fontsize=7, loc="lower right")
    return ax


def plot_pr_d(y, oof: dict, labels: dict, ax=None):
    ax = ax or plt.gca()
    yd = 1 - np.asarray(y)
    for name, p in oof.items():
        prec, rec, _ = precision_recall_curve(yd, 1 - p)
        ax.plot(rec, prec, label=f"{labels[name]} ({average_precision_score(yd, 1 - p):.3f})",
                ls="--" if name in ("majority", "pca_logreg") else "-")
    ax.axhline(yd.mean(), color="grey", lw=0.8, ls=":")
    ax.set(xlabel="recall (D)", ylabel="precision (D)", title="Precision-recall for D (out-of-fold)",
           ylim=(0, 1.02))
    ax.legend(fontsize=7, loc="lower left")
    return ax


def plot_confusion_matrices(y, oof: dict, labels: dict):
    n = len(oof)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3 * rows))
    for ax, (name, p) in zip(axes.flat, oof.items()):
        cm = confusion_matrix(y, (p >= THRESHOLD).astype(int), labels=[0, 1])
        ConfusionMatrixDisplay(cm, display_labels=["D", "R"]).plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(labels[name], fontsize=9)
    for ax in axes.flat[n:]:
        ax.axis("off")
    fig.suptitle("Confusion matrices (out-of-fold, threshold 0.5)")
    fig.tight_layout()
    return fig


def save_figures(out: dict) -> None:
    """Write the step 5.3 figures to ``outputs/figures/clf_*.png``."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    y, oof, summary = out["y"], out["oof"], out["summary"]
    labels = {n: s["label"] for n, s in summary.items()}

    fig, ax = plt.subplots(figsize=(8, 1.5 + 0.35 * len(summary)))
    plot_comparison(summary, ax=ax)
    ax.set_title("PR-AUC for D: nested CV, 10-seed CV and 2024 holdout")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "clf_comparison.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
    plot_roc(y, oof, labels, axes[0])
    plot_pr_d(y, oof, labels, axes[1])
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "clf_roc_pr.png", dpi=150)
    plt.close(fig)

    fig = plot_confusion_matrices(y, oof, labels)
    fig.savefig(FIGURES_DIR / "clf_confusion_matrices.png", dpi=150)
    plt.close(fig)
    print("Wrote clf_comparison.png, clf_roc_pr.png, clf_confusion_matrices.png")
