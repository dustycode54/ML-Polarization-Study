"""Step 4.1: principal component analysis of the county features.

Standardize -> ``PCA()`` on all 18 frozen ``FEATURES``. PCA is unsupervised,
so it does not need the collinear pairs removed as the classifiers do
(step 3.3). Collinear features simply load on the same component.

The PCA is fit on the **2024 rows** (one row per county, step 4.2), and the
other years are projected into the same space. That keeps one fixed
coordinate system for the app's scatter and the Phase 7 cluster migration.

PCA component signs are arbitrary (an SVD can return ``v`` or ``-v``).
``orient`` flips them so the names stay true on every refit:

* **PC1 "Urbanicity"**: positive = dense, educated, diverse, growing;
  negative = rural, older, whiter, veteran-heavy, farming/mining.
* **PC2 "Economic distress"**: positive = higher poverty and unemployment;
  negative = higher income, home values and home ownership.

Names were assigned from the loadings in ``notebooks/03_pca_clustering.ipynb``.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline

from src.features.build_features import FEATURES
from src.features.preprocess import build_preprocessor

PCA_FEATURES = list(FEATURES)
FIT_YEAR = 2024
# Keep the fewest components that explain at least this share of variance
# (the plan suggests 80-90%).
VARIANCE_TARGET = 0.85

# Sign convention: the loading on this feature is made positive for each PC.
PC_ANCHORS = {0: "log_density", 1: "pct_poverty"}
PC_NAMES = {0: "Urbanicity", 1: "Economic distress"}


def orient(pca: PCA, features: list[str]) -> PCA:
    """Flip component signs in place so each ``PC_ANCHORS`` loading is positive."""
    for i, feat in PC_ANCHORS.items():
        if i < pca.n_components_ and pca.components_[i, features.index(feat)] < 0:
            pca.components_[i] *= -1
    return pca


def fit_pca(df: pd.DataFrame, features: list[str] = PCA_FEATURES, n_components=None) -> Pipeline:
    """Fit ``Pipeline([prep, PCA])`` on ``df`` (typically the 2024 rows)."""
    prep = build_preprocessor(features)
    Z = prep.fit_transform(df)
    pca = orient(PCA(n_components, svd_solver="full").fit(Z), list(features))
    return Pipeline([("prep", prep), ("pca", pca)])


def variance_table(pca: PCA) -> pd.DataFrame:
    """Explained and cumulative variance per component."""
    evr = pca.explained_variance_ratio_
    return pd.DataFrame({
        "explained_variance": evr,
        "cumulative": np.cumsum(evr),
        "eigenvalue": pca.explained_variance_,
    }, index=pd.Index([f"PC{i + 1}" for i in range(len(evr))], name="component"))


def n_components_for(pca: PCA, target: float = VARIANCE_TARGET) -> int:
    """Fewest components whose cumulative explained variance reaches ``target``."""
    return int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), target) + 1)


def loadings(pca: PCA, features: list[str], n: int | None = None) -> pd.DataFrame:
    """Feature x component loadings (the eigenvector weights)."""
    n = n or pca.n_components_
    return pd.DataFrame(pca.components_[:n].T, index=features,
                        columns=[f"PC{i + 1}" for i in range(n)])


def scree_plot(pca: PCA, target: float = VARIANCE_TARGET, ax=None):
    """Bar = per-component variance; line = cumulative; dashed = target."""
    ax = ax or plt.gca()
    vt = variance_table(pca)
    x = np.arange(1, len(vt) + 1)
    ax.bar(x, vt["explained_variance"], color="#9ecae1", label="per component")
    ax.plot(x, vt["cumulative"], marker="o", color="#08519c", label="cumulative")
    ax.axhline(target, ls="--", color="grey", lw=1)
    n = n_components_for(pca, target)
    ax.axvline(n, ls=":", color="#b2182b", lw=1.2)
    ax.annotate(f"{n} PCs = {vt['cumulative'].iloc[n - 1]:.0%}", (n, target),
                xytext=(6, -16), textcoords="offset points", color="#b2182b")
    ax.set(xlabel="component", ylabel="share of variance", xticks=x, ylim=(0, 1.02))
    ax.legend(loc="center right")
    return ax


def biplot(scores: np.ndarray, pca: PCA, features: list[str], ax=None, top: int = 8,
           c=None, scale: float | None = None, **scatter_kw):
    """PC1-PC2 scatter with arrows for the ``top`` features with the longest
    loadings in the PC1-PC2 plane."""
    ax = ax or plt.gca()
    ax.scatter(scores[:, 0], scores[:, 1], c=c, **scatter_kw)
    L = loadings(pca, features, 2)
    length = np.hypot(L["PC1"], L["PC2"])
    scale = scale or 0.85 * np.abs(scores[:, :2]).max() / length.max()
    for feat in length.sort_values(ascending=False).index[:top]:
        x, y = L.loc[feat] * scale
        ax.arrow(0, 0, x, y, color="black", alpha=0.6, width=0.01, head_width=0.15,
                 length_includes_head=True)
        ax.annotate(feat, (x, y), fontsize=8, ha="left" if x >= 0 else "right",
                    va="bottom" if y >= 0 else "top")
    ax.axhline(0, color="grey", lw=0.5)
    ax.axvline(0, color="grey", lw=0.5)
    vr = pca.explained_variance_ratio_
    ax.set(xlabel=f"PC1 {PC_NAMES[0]} ({vr[0]:.0%})", ylabel=f"PC2 {PC_NAMES[1]} ({vr[1]:.0%})")
    return ax
