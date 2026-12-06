# CMPSC 445 — Final Exam Review (Lectures 7–13)

> **Exam:** 15 questions · 50 min · short answer / multiple choice / essay · Calculator + MS Paint only  
> **Coverage:** Lectures 7–12 mainly (+ Lecture 13 Neural Networks "outside coverage" possible)  
> **Search tip:** every section has a tag like `[L8-SVM]`. Ctrl+F the tag or a keyword. "⚠️" = slide quirk/trap. "(p##)" = slide page number.

---

## 0. INDEX

| Tag | Topic | Jump |
|---|---|---|
| `[FORMULAS]` | One-page formula sheet | §1 |
| `[L7-FE]` | Feature engineering, feature selection, curse of dimensionality, PCA | §2 |
| `[L8-SVM]` | SVM, kernels, soft margin, classification metrics (precision/recall/F1/ROC) | §3 |
| `[L9-CLUST]` | Clustering, K-means, DBSCAN, hierarchical, sklearn Pipeline/ColumnTransformer | §4 |
| `[L10-ENS]` | Ensembles, voting, bagging, random forest, bias/variance, AdaBoost, GBM, XGBoost | §5 |
| `[L11-NLP]` | Natural language, char encoding (ASCII/UTF-8), tokenization, POS, NER, stemming, lemmatization | §6 |
| `[L12-TEXT]` | Bag of words, TF-IDF, sentiment analysis, NMF topic modeling | §7 |
| `[L13-NN]` | Hebbian, perceptron, activations, MLP, backprop, gradient descent, RNN | §8 |
| `[COMPARE]` | Side-by-side comparison tables | §9 |
| `[TRAPS]` | Slide quirks & common traps | §10 |
| `[ESSAY]` | Likely essay/short-answer questions with model answers | §11 |

---

## 1. FORMULA SHEET `[FORMULAS]`

### Metrics (L8)
| Metric | Formula | Meaning |
|---|---|---|
| Accuracy | (TP+TN)/(TP+TN+FP+FN) | Out of all predictions, how many right |
| Precision | TP/(TP+FP) | Of predicted positives, how many truly positive (spam detection) |
| Recall = TPR = Sensitivity | TP/(TP+FN) | Of actual positives, how many found (medical, anomaly) |
| F1 | 2·P·R/(P+R) = 2/(1/P + 1/R) | Harmonic mean of P and R |
| FPR | FP/(FP+TN) | ROC x-axis |
| AP | ∫₀¹ P(R) dR | Area under PR curve |
| mAP | (1/C) Σ APᵢ | Mean AP over classes. e.g. (0.90+0.85+0.95)/3 = 0.90 |

### SVM (L8)
- Hyperplane: **w·x + b = 0**; margin planes H1: w·x+b = +1, H2: w·x+b = −1
- Distance point→line: |Ax₀+By₀+c| / √(A²+B²) → general: |w·x+b| / ‖w‖
- Distance H0→H1 = **1/‖w‖**; total margin = **2/‖w‖** → maximize margin ⇔ **minimize ‖w‖²/2**
- Hard margin: min ½‖w‖² s.t. **yᵢ(w·xᵢ+b) ≥ 1**
- Soft margin: min ½‖w‖² + **C Σξᵢ** s.t. yᵢ(w·xᵢ+b) ≥ 1−ξᵢ, ξᵢ ≥ 0
- Lagrangian: L_P = ½‖w‖² − Σ aᵢyᵢ(xᵢ·w + b) + Σ aᵢ
- From ∂L/∂w=0: **w = Σ aᵢyᵢxᵢ**; from ∂L/∂b=0: **Σ aᵢyᵢ = 0**
- Dual: max L_D = Σaᵢ − ½ ΣΣ aᵢaⱼyᵢyⱼ(xᵢ·xⱼ), s.t. Σaᵢyᵢ = 0, aᵢ ≥ 0 (soft: **0 ≤ aᵢ ≤ C**)
- b = yₖ − w·xₖ for any k with 0 < aₖ < C
- Decision: **f(x) = Σ aᵢyᵢ K(xᵢ, x) + b** → +1 if f>0, −1 if f<0
- Kernels: Linear xᵀxᵢ · Polynomial (γxᵀxᵢ + 1)ᵖ · RBF exp(−γ‖x−xᵢ‖²) [= exp(−‖x−xᵢ‖²/2σ²)] · Sigmoid tanh(β₀xᵀxᵢ + β₁)
- sklearn gamma='scale' = 1/(n_features · X.var())
- OvO: K(K−1)/2 classifiers; OvR: K classifiers
- SVR: |yᵢ − f(xᵢ)| ≤ ε

### PCA (L7)
- Cov(X,Y) = Σ(Xᵢ−X̄)(Yᵢ−Ȳ)/(n−1); Corr = Cov/(σ_X σ_Y)
- K_X = W Λ Wᵀ (eigendecomposition: W = eigenvector matrix, Λ = diagonal eigenvalues)
- Projection: **zᵢ = Wᵀxᵢ** ; reconstruction x ≈ Wz = z₁w₁ + … + z_d w_d
- Explained variance ratio of PCk = λₖ / Σλ

### Clustering (L9)
- SSE (inertia) = Σ ‖xᵢ − μ_(cluster of i)‖²  (k-means minimizes this)
- Silhouette **S(i) = (b(i) − a(i)) / max{a(i), b(i)}**, range [−1, 1]
  - a(i) = avg distance to points in own cluster (cohesion)
  - b(i) = avg distance to points in other cluster(s) (separation; standard def = *nearest* other cluster)
- Hierarchical complexity O(n²)

### Ensembles (L10)
- Majority vote: ŷ = mode{C₁(x),…,Cₘ(x)}
- Weighted vote: ŷ = argmaxᵢ Σⱼ wⱼ χ_A(Cⱼ(x) = i)
- Soft vote: ŷ = argmaxᵢ Σⱼ wⱼ pᵢⱼ
- Ensemble error (n indep. classifiers, error ε): **ε_ens = Σ_{k=⌈n/2⌉}^{n} C(n,k) εᵏ(1−ε)ⁿ⁻ᵏ** — n=11, ε=0.25 → **0.034**
- GBM: F₀ = mean(y) (regression) or log-odds (classification); rₘ = −∂L/∂F (residual y−ŷ for MSE); **Fₘ(x) = Fₘ₋₁(x) + γₘhₘ(x)**
- Bagging draw prob: each draw picks a given point with prob 1/n (with replacement)
- Balanced class weight: wⱼ = n_samples / (n_classes · nⱼ)

### NLP / Text (L11–L12)
- Zipf's law: f(r) ∝ 1/r (10th most common word ≈ 1/10 freq of most common)
- TF-IDF (slide def): **W(t,d) = [TF(t,d)/M(d)] × log(N/DF(t))**
- sklearn TfidfVectorizer (smooth_idf=True): **idf(t) = ln((1+N)/(1+DF)) + 1**; tfidf = raw count × idf
- NMF: min_{W≥0,H≥0} ‖X − WH‖²_F ; X (docs×terms) ≈ W (docs×topics) · H (topics×terms)

### Neural Nets (L13)
- Hebbian: Δwᵢⱼ = α yⱼ xᵢ (unsupervised, "fire together, wire together")
- Perceptron rule: **Δwᵢⱼ = α (tⱼ − yⱼ) xᵢ** (t = target)
- Neuron: y = g(w₀ + Σ xᵢwᵢ) = g(wᵀx + b)
- Sigmoid σ(z) = 1/(1+e⁻ᶻ), σ' = σ(1−σ) · tanh(z) = (eᶻ−e⁻ᶻ)/(eᶻ+e⁻ᶻ), range (−1,1) · ReLU = max(0,z) · ELU: x if x>0 else α(eˣ−1)
- Loss: ½(t−y)² or SSE Σ(yᵢ−ŷᵢ)²
- GD: **w := w − α∇Q(w)**; SGD: w := w − α∇Qᵢ(w); Δwᵢⱼ = −α ∂Q/∂wᵢⱼ
- 2-layer net: ŷ = σ(W₂ σ(W₁x + b₁) + b₂)
- Chain rule: ∂L/∂W = ∂L/∂ŷ · ∂ŷ/∂z · ∂z/∂W = 2(y−ŷ) · σ'(z) · x
- RNN: **hₜ = tanh(W_hh hₜ₋₁ + W_xh xₜ)**, **yₜ = W_hy hₜ**

---

## 2. LECTURE 7 — FEATURE ENGINEERING & PCA `[L7-FE]`

### 2.1 Features `[L7-FEATURE]`
- **Feature** = individual measurable property of the phenomenon observed; the inputs to an ML model. (Speech: noise ratios, length of sounds, relative power; MFCC.)
- Extracting computer-measurable features is "an art."
- **Good feature set**: many *independent* features that each *correlate well with the class*.
- Feature engineering is **iterative** (not one-shot) and **domain-specific** (learners are general-purpose).
- **Automated FE**: generate many candidate features & select best → *danger of overfitting*. Deep learning representation learning: **autoencoder, contrastive learning, self-supervised learning**.

### 2.2 Feature Selection `[L7-SELECT]`
**Definition:** reducing number of input variables. **Why:** ↓ computational cost, ↑ model performance, remove non-informative/redundant predictors (non-informative vars add uncertainty).

| Type | Uses target? | How | Model-dependent? | Example |
|---|---|---|---|---|
| **Unsupervised** | No | Remove *redundant* vars | — | Correlation between features |
| **Filter** | Yes | Statistical relationship feature↔target, one at a time (univariate) | **No** (independent of model) | Correlation, mutual info, chi², ANOVA |
| **Wrapper** | Yes | Train many models on different subsets, use performance (accuracy, F1) | **Yes** | RFE; computationally expensive |
| **Intrinsic / Embedded** | Yes | Selection happens during training | Yes | Decision trees (split selection builds feature hierarchy), Lasso |

- Unsupervised removes **redundant**; supervised removes **irrelevant**.
- Filter methods are **univariate** → **interactions between inputs are NOT considered**.

**RFE (Recursive Feature Elimination)** — wrapper:
1. Train with all features
2. Rank importance (linear model weights / tree feature importances)
3. Greedy elimination: remove least important feature(s), retrain
4. Iterate until desired number

**Choosing a filter statistic (by data type)** `[L7-STATS]`
| Input | Output | Problem | Statistic | sklearn |
|---|---|---|---|---|
| Numerical | Numerical | Regression | **Pearson** (linear), **Spearman** rank (nonlinear, monotonic) | `f_regression` |
| Numerical | Categorical | Classification | **ANOVA** (linear) | `f_classif` |
| Categorical | Numerical | Regression (uncommon) | Same as num-in/cat-out (ANOVA) | — |
| Categorical | Categorical | Classification | **Chi-squared**, **Mutual information** | `chi2`, `mutual_info_classif` |
| Any | Any | — | Mutual information | `mutual_info_classif` / `mutual_info_regression` |

- **SelectKBest**: keep top k by score function. `SelectKBest(score_func=f_regression, k=10)`
- **SelectPercentile**: keep top X% of features.
- Mixed features + continuous target → encode first, then f_regression (with caution). Chi2 needs non-negative counts.
- Tricks: treat categorical as ordinal; bin numeric into categories; transform to Gaussian.
- **"There is no best feature selection method"** — experiment systematically.

### 2.3 Curse of Dimensionality `[L7-CURSE]`
- Algorithms fine in low-D become **intractable** in high-D.
- ↑ dimensionality → ↑ volume of space → ↓ **density** of data → insufficient data for good estimates. Extra features may add **noise**.
- Generalizing becomes **exponentially harder**: 100 binary features → 2¹⁰⁰ ≈ 10³⁰ possible inputs; even a trillion examples cover a tiny fraction.
- **Overfitting**: e.g. 100% train accuracy, 50% test. Learns random noise instead of signal; training data doesn't represent population.
- **Combat overfitting**: cross-validation; regularization term (penalize more complex classifiers → favor smaller ones); efficient signal representation (dimensionality reduction).

### 2.4 PCA — Concepts `[L7-PCA]`
- **Unsupervised** dimensionality reduction. Represents data with approximately equivalent data in reduced dimension.
- Transforms observed variables into **latent variables** that retain most information (e.g. fatigue, insomnia, loss of interest → "depression").
- Finds directions of **maximum variance** in the projected space.
- **Principal direction** = direction explaining max variance (eigenvector). **Principal component** = projected value onto that direction.
- PCA = **rotation + projection + selection**.
- Why: features redundant/noisy (100 sensors: 2 important, 10 marginal, 88 useless) → keep a few components. Works **without domain knowledge**.

**Applications**
- Standalone: **visualization** (2D/3D), **compression** (images, signals), simplifying business decisions (300 financial instruments → 3–4 PCs).
- Preprocessing: reduce dimensions; **de-noise** (high-variance components = signal, low = noise); **remove multicollinearity** (PCs are orthogonal/uncorrelated → improves numerical stability for matrix inversion, reduces overfitting).

| Advantages | Disadvantages | Limitations |
|---|---|---|
| Easy to compute | **Low interpretability** of PCs | **Sensitive to feature scale** (standardize!) |
| Speeds up other ML algorithms (faster convergence) | Info loss vs dim-reduction trade-off; huge loss if important info has *low* variance | **Not robust to outliers** |
| Counteracts high-dim issues, prevents overfitting | **Ignores the target** — does NOT pick directions that best separate classes, only max variance | Assumes **linear** relationships |

### 2.5 PCA — Procedure `[L7-PCA-STEPS]`
1. **Standardize** continuous variables (if different scales) — otherwise large-range vars dominate (height in mm vs weight in tons).
   - Essential: different units (m vs $), different natural scales (0–1 vs 0–1000).
   - Harmful: features with naturally small variance that are noise-dominated (scaling inflates noise); when variance magnitudes carry meaning (physics, finance).
2. **Covariance matrix** (or correlation matrix for standardized data). D×D, K_X(i,j) = cov(Xᵢ, Xⱼ).
3. **Eigenvalues & eigenvectors** of covariance: `eigenvalues, eigenvectors = numpy.linalg.eig(cov_matrix)`; K_X = WΛWᵀ.
4. **Select PCs** — by explained variance, **scree plot**, or cumulative variance threshold (drop low-eigenvalue components).
5. Order eigenvectors by **decreasing eigenvalue** → principal directions; form feature vector (matrix of kept eigenvectors).
6. **Project**: PC1 = X·v₁ ; zᵢ = Wᵀxᵢ.
   - Example (p48): W = [0.6778736, 0.7351785], x = [0.5, 0.5] → z = 0.5·0.6779 + 0.5·0.7352 ≈ **0.7065**.
- **New data**: use the **same mean and std from training data** to standardize, then project.
- Example (p45): PC1 96%, PC2 4% variance → keep PC1.

### 2.6 PCA in sklearn `[L7-PCA-SK]`
```python
from sklearn.decomposition import PCA
pca = PCA(n_components=2); pca.fit(X)
pca.explained_variance_ratio_   # fraction of variance per PC
pca.singular_values_            # singular values of centered X
```
- sklearn **centers but does NOT scale** before SVD. PCA mathematically requires centering, scaling is optional.
- Iris example: 4 features → 2D visualization. Model accuracy example: 0.790 without PCA → 0.844 with PCA.

### 2.7 Appendix tools
- **LIME**: explains individual predictions by locally approximating with interpretable model; perturbs input. Model-agnostic.
- **SHAP**: Shapley values from cooperative game theory; considers all feature combinations; consistent, theoretically sound.
- **t-SNE**: *nonlinear* dim reduction to 2D/3D preserving **local neighborhood** relationships.

---

## 3. LECTURE 8 — SUPPORT VECTOR MACHINE `[L8-SVM]`

### 3.1 Intro `[L8-INTRO]`
- Simple linear models too simple → SVM transforms input via **nonlinear mapping** so classes are linearly separable in new space; a straight line in new space isn't straight in original.
- Polynomial decision boundaries (e.g. w₁a₁³ + w₂a₁²a₂ + …) → issues: **computational complexity** and **overfitting** (need many examples).
- SVM finds the **maximum margin hyperplane**.
- History: pre-1980 linear; 1980s decision trees & NNs (nonlinear but local minima, little theory); 1990s SVM (**1995**) — efficient nonlinear + nice theory.
- **Key ideas:** (1) kernel functions for nonlinear separation; (2) **convex quadratic optimization → unique global optimum**; (3) optimization-driven, not heuristic/greedy.
- Works best on **smaller datasets**; classification & regression (mostly classification); high performance with little tuning.
- Types: **Linear SVM**, **Non-linear SVM** (kernel trick).

### 3.2 Geometry & Terms `[L8-TERMS]`
- **Hyperplane** H = {x | wᵀx = b}; w is the normal vector. Projection of origin onto H: x = bw/‖w‖².
- **Support vectors**: points closest to the hyperplane; hardest to classify; **at least one per class**; they *uniquely define* the max-margin hyperplane. Removing/moving them changes the boundary; **moving other points has no effect**.
- **Margin**: distance between hyperplane and nearest points (support vectors). Larger = better.
- H1: w·x+b=+1, H2: w·x+b=−1, H0 (median): w·x+b=0. d+ = d− = 1/‖w‖. Margin = d+ + d− = **2/‖w‖**.
- Constraint combined: **yᵢ(w·xᵢ+b) ≥ 1** (no points between H1 and H2).
- Quadratic problem → paraboloid → **single global minimum**. Solved with **Lagrange multipliers**.
- Only support vectors have **nonzero aᵢ** → reduces dimensionality of the solution.
- Dual has **no dependence on w and b**; only depends on **dot products xᵢ·xⱼ** (this enables the kernel trick).
- Logistic regression vs SVC: LR uses all points/probabilities; SVC only depends on support vectors / margin.

### 3.3 Soft Margin `[L8-SOFT]`
- Not linearly separable/noisy → add **slack variables ξᵢ** (how much point i violates the margin) → "soft" margin.
- Objective: wᵀw + **CΣξᵢ**, s.t. yᵢ(wᵀxᵢ+b) ≥ 1−ξᵢ, ξᵢ ≥ 0.
- **C trades off** margin size vs fitting training data (controls overfitting).

| | Large C | Small C |
|---|---|---|
| Margin violations | Very expensive | Cheap |
| Margin | Smaller | Larger |
| Behavior | Tries to classify every point correctly | Accepts some misclassification |
| Risk | Overfitting | Underfitting, but **often generalizes better** |
| Regularization (standard ML meaning) | **Weaker** | **Stronger** |

- ⚠️ Slide 33 says "C small → weak regularization, C large → strong regularization" (it means strength of the *penalty on violations*). sklearn doc (slide 54): "strength of regularization is **inversely proportional to C**." If asked, explain both: large C = heavy penalty on errors = less regularized/tighter fit.
- Dual same as hard margin except **0 ≤ αᵢ ≤ C**.
- Support vectors in soft margin (nonzero αᵢ):
  - ξᵢ = 0 → exactly on margin (classical SV)
  - 0 < ξᵢ < 1 → inside margin, still correctly classified
  - ξᵢ > 1 → **misclassified**
  - SVs are never strictly outside the margin.

### 3.4 Kernels / Nonlinear SVM `[L8-KERNEL]`
- Map to higher-dim space to gain linear separability: e.g. x → {x², x} makes 1D data separable by quadratic.
- Computing φ(xᵢ)·φ(xⱼ) explicitly is expensive → **kernel function K(xᵢ,xⱼ) = φ(xᵢ)·φ(xⱼ)**; **no need to know or compute φ**.
- **Kernel trick**: implicitly operate in high-dim space without computing the transformation.
- Kernel = measure of **similarity** between two points (in transformed space); generalizes inner-product similarity. Name: "central part, like a seed."
- Polynomial example: (xᵢxⱼ+1)¹⁰ in 1D = Σₖ C(10,k)(xᵢxⱼ)ᵏ → φ(x) = [√C(10,0)x⁰, …, √C(10,10)x¹⁰] (11-dim).
- Nonlinear decision: f(x) = Σ aᵢyᵢK(xᵢ,x) + b — **no explicit w in input space**.

| Kernel | Formula | User-set param |
|---|---|---|
| Linear | xᵀxᵢ | — |
| Polynomial | (xᵀxᵢ + 1)ᵖ (sklearn: (γxᵀxᵢ+1)ᵖ) | degree p |
| RBF (Gaussian) | exp(−‖x−xᵢ‖²/2σ²) = exp(−γ‖x−xᵢ‖²) | width σ² / γ |
| Sigmoid (2-layer NN) | tanh(β₀xᵀxᵢ + β₁) | works only for some β₀, β₁ |

- Kernel choice affects which points become support vectors and performance → tune kernels + hyperparams systematically (grid search).

### 3.5 Classification Metrics `[L8-METRICS]`
- Bird classifier: 95% accuracy but only 5% of images are birds → predicting "not bird" always = 95%. **Accuracy is misleading on skewed/imbalanced data**; "not all mistakes are equal."
- **TP** birds called birds · **TN** non-birds called non-bird · **FP** non-birds called birds · **FN** birds missed.
- Precision → when FP is costly (spam detection). Recall → when FN is costly (cancer diagnosis, machine fault, anomaly detection).
- **Cancer screening prefers higher recall.**
- **ROC**: from WWII radar. x = FPR, y = TPR. Sweeping threshold → curve. Better → upper-left. **AUC**: 1.0 perfect, **0.5 random**.
- **PR curve**: better for **highly imbalanced** data (medical, fraud, anomaly). ↑recall usually ↓precision.
- **AP**: sort by confidence → P & R at thresholds → area under PR curve. Higher AP = better ranking.
- **mAP**: mean of per-class AP; used in object detection (YOLO), image retrieval.

**Worked example** (generic): TP=40, FP=10, FN=20, TN=30 → Acc = 70/100 = 0.70; P = 40/50 = 0.80; R = 40/60 = 0.667; F1 = 2(0.8)(0.667)/(1.467) = **0.727**.

### 3.6 sklearn SVC `[L8-SK]`
```python
sklearn.svm.SVC(C=1.0, kernel='rbf', degree=3, gamma='scale', decision_function_shape='ovr')
```
- `kernel`: 'linear','poly','rbf'(default),'sigmoid','precomputed'
- `degree`: for poly only (default 3). `gamma`: 'scale' = 1/(n_features·X.var()), or 'auto', or float.
- Multiclass internally **one-vs-one**; `decision_function_shape='ovr'` (default) vs 'ovo'.
- `class_weight='balanced'` → wⱼ = n_samples/(n_classes·nⱼ); Cⱼ = C·wⱼ (per-class C).
- Attributes: `class_weight_`, `classes_`, `support_vectors_` (empty if precomputed).
- `kernel='precomputed'`: pass kernel matrix K (K[i,j] = K(xᵢ,xⱼ)) to fit — for custom kernels.
- **SVR** for regression: fit f(x)=w·x+b within ε-tube: |yᵢ − f(xᵢ)| ≤ ε.

**Multiclass**
| | One-vs-Rest (OvR) | One-vs-One (OvO) |
|---|---|---|
| # classifiers | K | **K(K−1)/2** |
| Predict | highest decision function value | voting |
| K=4 example | 4 | 6 |

---

## 4. LECTURE 9 — CLUSTERING, K-MEANS, PIPELINES `[L9-CLUST]`

### 4.1 Clustering basics `[L9-BASICS]`
- Partition data into groups where objects are more similar within a cluster than to other clusters. **Unsupervised.**
- Why: **Meaningfulness** (expand domain knowledge — gene expression → patients responding differently) and **Usefulness** (intermediate step in pipeline — customer segmentation → targeted ads).
- Factors in choosing: dataset features, number of outliers, number of objects.
- 3 categories: **Partitional (K-means)**, **Hierarchical (Agglomerative)**, **Density-based (DBSCAN)**.

| | Partitional (K-means) | Hierarchical | Density (DBSCAN) |
|---|---|---|---|
| Idea | Nonoverlapping groups; each object in exactly one cluster; each cluster ≥1 object | Build hierarchy (dendrogram) | Dense regions separated by low-density regions |
| Need k? | **Yes** | Yes, usually (cut dendrogram at depth) | **No** (needs eps, MinPts) |
| Deterministic? | **No** (random init) | **Yes** | (mostly yes) |
| Strengths | Spherical clusters | Reveals finer relationships; **interpretable dendrogram** | **Nonspherical shapes; resistant to outliers** |
| Weaknesses | Complex shapes, different sizes, **different densities** | **O(n²)** expensive; **sensitive to noise & outliers** | **High-dimensional** data (points equidistant → hard to pick ε); **low-density clusters** treated as noise |

- **Agglomerative** = bottom-up: merge two most similar until one cluster.
- **Divisive** = top-down: start as one cluster, split least similar until single points.

### 4.2 DBSCAN `[L9-DBSCAN]`
- Ester et al. **1996**; Density-Based Spatial Clustering of Applications with Noise. Finds clusters of **any shape** with noise.
- Params: **eps (ε)** = neighborhood radius; **MinPts** = min neighbors within ε.
- **Core point**: neighbor count (within ε) ≥ MinPts.
- **Border point**: < MinPts neighbors but lies in ε-neighborhood of a core point.
- **Noise/outlier**: neither core nor border.
- Example (p16): MinPts=6; x has 6 neighbors → core; y fewer but in x's neighborhood → border; z → noise.
- Algorithm: (1) find neighbors, identify core points; (2) join neighboring core points into clusters; (3) each non-core point → add to neighboring cluster if near a core point, else noise.
- Pseudo-code: for unvisited P: N = neighborhood(P,ε); if |N| < MinPts mark noise (tentative); else new cluster, expand: for each Q in N, if Q is core add its neighbors to N; add Q to C; tentative noise → reclassified as border.
- ⚠️ Whether a point counts itself in its neighborhood depends on convention (sklearn counts the point itself). State your assumption on exam.

### 4.3 K-Means `[L9-KMEANS]`
1. Choose k; **randomly initialize k centroids**.
2. **Expectation (E) step**: assign each point to nearest centroid.
3. **Maximization (M) step**: recompute each centroid as **mean** of its points.
4. Repeat until centroids don't change.
- Quality: **SSE** = sum of squared Euclidean distances to closest centroid; k-means **minimizes SSE** (= inertia).
- **Initialization matters**: different inits → different SSE/assignments (nondeterministic). Fix: run many random inits and keep best (lowest SSE).

**sklearn.cluster.KMeans**
```python
KMeans(n_clusters=8, init='k-means++', n_init='auto', max_iter=300, tol=1e-4, random_state=None, algorithm='lloyd')
```
- `init='k-means++'`: sample initial centroids by probability based on contribution to inertia (spread-out seeds). `'random'`: random rows.
- `n_init='auto'`: **10 runs if init='random', 1 if 'k-means++'**; best inertia kept.
- `max_iter=300`; `tol=1e-4` (Frobenius norm of center change).

**Choosing k** `[L9-K]` — complementary, not one preferred:
- **Elbow method**: run k-means for increasing k, plot SSE; pick the "elbow" where curve bends (trade-off error vs # clusters).
- **Silhouette coefficient**: S(i) = (b−a)/max(a,b), range **−1 to 1**; larger = better fit to own cluster. Average over all samples; pick k with highest average.
  - S ≈ 1 well clustered; S ≈ 0 on boundary; S < 0 probably wrong cluster.
  - TCGA example silhouette ≈ 0.51.

### 4.4 sklearn Pipeline & ColumnTransformer `[L9-PIPE]`
- **Pipeline**: chains steps **sequentially** (multiple transformations on the *same* columns). Less repetitive code for train/test; can be cross-validated as one object.
  - `Pipeline(steps=[('name', estimator), ...])`; intermediate steps must implement **fit and transform**; final may be a predictor; all must define fit.
  - Attributes: `named_steps`, `classes_`, `n_features_in_`, `feature_names_in_`.
- **ColumnTransformer**: **parallel** preprocessing of different column subsets; concatenates outputs into one feature space.
  - `ColumnTransformer(transformers=[(name, transformer, columns), ...], remainder='drop', n_jobs=None)`
  - transformer can be 'drop' or 'passthrough'. **remainder default 'drop'** (unspecified columns dropped). `n_jobs=-1` = all processors.

**9-step pipeline recipe (job-change dataset)**
1. Import data & encode ordinal features (map) — optional
2. Define num_cols and cat_cols
3. Create pipelines — numeric: `SimpleImputer(strategy='mean')` + `MinMaxScaler()`; categorical: `SimpleImputer(strategy='most_frequent')` + `OneHotEncoder(handle_unknown='ignore')` (ignore avoids errors on unseen test categories)
4. ColumnTransformer combining both
5. Final Pipeline: `[('col_trans', col_trans), ('model', LogisticRegression())]`
6. Display: `set_config(display='diagram'); display(clf_pipeline)`
7. Split: `train_test_split(X, y, test_size=0.2, stratify=y)`
8. `fit`, `predict`, `score` (accuracy for LR)
9. Save: `joblib.dump(pipe, "pipe.joblib")`, `joblib.load(...)` (efficient for large NumPy arrays)

**K-means pipeline (TCGA gene expression: 881 samples, 20,531 genes, 5 cancer types BRCA/COAD/KIRC/LUAD/PRAD)**
- `LabelEncoder` for true labels → `preprocessor = Pipeline([("scaler", MinMaxScaler()), ("pca", PCA(n_components=2))])` → `clusterer = Pipeline([("kmeans", KMeans(n_clusters=5, init="k-means++", n_init=50, max_iter=500))])` → `pipe = Pipeline([("preprocessor", ...), ("clusterer", ...)])` → `silhouette_score`.
- MinMaxScaler used when you **don't assume features are normally distributed**.

**Applications of clustering**: gene families, tissue types in 3D images, grouping products, communities, recommender preferences, **anomaly detection**, crime hot spots.

---

## 5. LECTURE 10 — ENSEMBLE MODELS `[L10-ENS]`

### 5.1 Why ensembles `[L10-WHY]`
- Combine classifiers into a **meta-classifier** with better **generalization** than each alone (e.g. 10 experts → majority vote = mode).
- Built from **different algorithms**, or **same algorithm on different training subsets**.
- Assumption: classifiers **independent, errors uncorrelated, equal error rate ε**.
- Ensemble error is binomial: P(majority wrong) = Σ_{k≥⌈n/2⌉} C(n,k)εᵏ(1−ε)ⁿ⁻ᵏ.
- **n=11, ε=0.25 → ε_ens = 0.034** (k = 6..11).
- Works better **as long as ε < 0.5** (better than random guessing). If ε > 0.5, ensemble is *worse*.

### 5.2 Voting `[L10-VOTE]`
- **Hard voting**: over class labels. Weighted: ŷ = argmaxᵢ Σ wⱼ χ(Cⱼ(x)=i).
  - Example: C₁→0, C₂→0, C₃→1. Unweighted mode = **0**. Weights [0.2,0.2,0.6]: class0 = 0.4, class1 = 0.6 → **1**.
- **Soft voting**: over probabilities. ŷ = argmaxᵢ Σ wⱼ pᵢⱼ.
  - C₁=[0.9,0.1], C₂=[0.8,0.2], C₃=[0.4,0.6], w=[0.2,0.2,0.6]: p(0)=0.18+0.16+0.24=**0.58**, p(1)=0.02+0.04+0.36=**0.42** → **class 0**.
  - ⚠️ slide shows 0.6×0.06 and 0.4 — typo; correct is 0.6×0.6 → 0.42.
- `VotingClassifier(estimators=[(name, est)...], voting='hard'|'soft', weights=None)`.
- Tuning ensembles: different features, scaling, hyperparams per model, different base models.

### 5.3 Bagging & Random Forest `[L10-BAG]`
- **Bagging = Bootstrap AGGregatING**: train on **bootstrap samples** (random with replacement), combine by majority vote (classification) / averaging (regression). "Pull oneself up by one's bootstraps."
- **Reduces variance** of a black-box estimator; base models trained **independently/in parallel**.
- **Does NOT reduce bias**: 100 models each predicting 10 when truth is 20 → average still 10.

**Random Forest**
- Ensemble of **decision trees** + majority voting/averaging. Improves accuracy of unstable models, reduces overfitting; classification & regression.
- Extra randomness: subset of **samples AND features**.
- Steps: (1) bootstrap n records & m features from k records (k ≥ n); (2) build tree per subset; (3) each outputs; (4) majority vote (clf) / average (reg).
- Properties: **Diversity**, **Immune to curse of dimensionality** (each tree sees fewer features), **Parallelization**, **Stability**.
- Analogy: student asking many people which course to take, choosing the most suggested.

**sklearn**
```python
RandomForestClassifier(n_estimators=100, criterion='gini', max_depth=None, min_samples_split=2, max_features='sqrt', bootstrap=True, oob_score=False)
BaggingClassifier(estimator=None, n_estimators=10, max_samples=1.0, max_features=1.0, bootstrap=True, bootstrap_features=False)
```
- RF: n_estimators **100**; max_depth None = grow until pure; only decision trees (cannot change base model).
- Bagging: base estimator default **DecisionTreeClassifier**; n_estimators default **10** (conservative because base can be expensive); samples **with** replacement (bootstrap=True); features **without** replacement (bootstrap_features=False → every estimator sees all features by default).

| RandomForestClassifier | BaggingClassifier |
|---|---|
| Base model fixed = decision tree | **Any** base estimator |
| **Per-split** random feature subset | **Per-tree** feature subset (fixed for whole tree) |
| Tree can combine many features across depth → richer hypothesis space | Strictly smaller hypothesis space per tree |

- Example 7 features, max_features=5: RF → node1 {f2,f4,f5,f6,f7}, node2 {f1,f3,f4,f6,f7}… (different per node). Bagging → all nodes use {f1,f3,f4,f6,f7}.

### 5.4 Bias & Variance `[L10-BV]`
- **Bias**: systematic error from wrong assumptions; average prediction E_D[f(x|D)] far from truth f(x). High bias → high error regardless of dataset size.
- **Variance**: spread of predictions across different training datasets; f(x|D₁) very different from f(x|D₂).

| Combination | Meaning |
|---|---|
| High bias, low variance | Too simple → **underfitting** |
| Low bias, high variance | Too complex → **overfitting** |
| High bias, high variance | Inconsistent & inaccurate (improperly trained high-capacity model / mismatched inductive bias) |
| Low bias, low variance | **Ideal** |

- **Bagging → reduces variance. Boosting → reduces bias.**

### 5.5 Boosting & AdaBoost `[L10-ADA]`
- **Boosting**: convert **weak learners** (high bias, slightly better than random, e.g. **decision stump**) into strong learner; **sequential**; each model focuses on previous errors.
- Original idea: **Robert Schapire, 1990** ("The Strength of Weak Learnability"); originally **binary** classification.
- Original 4 steps: (1) equal weights; (2) train weak learner on weighted samples; (3) **increase weights of misclassified**; (4) combine with **weighted sum**.
- Original 3-model example: train C₁ on subset d₁ → raise selection prob of C₁ errors → train C₂ on d₂ → raise for C₂ errors → C₃ on d₃ → majority vote.
- **AdaBoost**: uses **complete training set** each round; reweights samples; weak learners = **stumps**; **classifier weight ↑ with accuracy**; sample weights updated each round (as selection probability or importance).

**AdaBoost pseudo-code (slide version, p41)**
1. w uniform, Σwᵢ = 1
2. For j in m rounds:
3. Cⱼ = train(X, y, w)
4. ŷ = predict(Cⱼ, X)
5. Weighted error ε = w · (ŷ ≠ y)
6. αⱼ = ε/(1−ε)  ⚠️ slide version
7. Update: w = w × αⱼ for **correct** samples (keep error weights same, decrease correct ones)
8. Normalize w = w/Σw
9. Final: ŷ = Σ (1−αⱼ) × predict(Cⱼ, X) > 0
- Standard textbook (Raschka) version: αⱼ = 0.5·ln((1−ε)/ε); w = w × exp(−αⱼ · ŷ · y); final ŷ = sign(Σ αⱼ·predict). Either way: **misclassified samples gain relative weight; accurate learners get more say**.

### 5.6 Gradient Boosting (GBM) `[L10-GBM]`
- Sequential weak learners (almost always **decision trees**), each trained on the **error of the whole ensemble so far**. Designed to minimize **bias**.
- Each learner predicts the **negative gradient of the loss** w.r.t. current prediction. For MSE, negative gradient = **residual (y − ŷ)** → "pseudo-residuals."
- **Differs from AdaBoost**: no resampling/reweighting at each stage; instead changes the **target** (residuals). All base models must be same type.
- Updates the **predicted output itself**, not parameters (unlike NN weights) — taking a step down the loss curve.

**Regression algorithm (car price example)**
1. **F₀ = mean of target** (minimizes MSE: dL/dγ = −(2/n)Σ(yᵢ−γ) = 0 → γ = ȳ; example γ = 14500). For classification F₀ = **log-odds** (most frequent class).
   - Why mean: good stable baseline; avoids overfitting to noise/outliers.
2. Pseudo-residuals rᵢ = yᵢ − Fₘ₋₁(xᵢ) = −∂L/∂F (up to constant).
3. Fit weak learner hₘ to residuals.
4. Find γₘ = argmin Σ(yᵢ − (Fₘ₋₁(xᵢ) + γhₘ(xᵢ)))²; **Fₘ = Fₘ₋₁ + γₘhₘ** (sklearn uses fixed learning_rate).
5. Repeat.

**Classification**: F₀ = log-odds of positive class → p = sigmoid(F) → residual rᵢ = yᵢ − pᵢ → fit tree → Fₘ = Fₘ₋₁ + η hₘ → final sigmoid → class.

| GBM Advantages | GBM Disadvantages |
|---|---|
| Often unbeatable accuracy | Keeps minimizing all errors → **overemphasizes outliers, overfitting** |
| Flexible loss functions & many hyperparams (#trees, tree params, subsampling, learning rate) | **Computationally & memory expensive** |
| Little preprocessing; handles categorical/numerical as-is | |

```python
GradientBoostingClassifier(loss='log_loss', learning_rate=0.1, n_estimators=100, subsample=1.0, criterion='friedman_mse', max_depth=3)
```
- loss 'log_loss' (binomial/multinomial deviance like LR) or 'exponential' (= AdaBoost).

### 5.7 XGBoost `[L10-XGB]`
- **Tianqi Chen & Carlos Guestrin, 2016**. eXtreme Gradient Boosting — "extreme" in **engineering** sense (speed & accuracy), not mathematical.
- Same sequential procedure as GBM, plus:
  - **Second-order optimization** (gradient + **Hessian**)
  - **Explicit regularization** of tree complexity Ω(fₖ) (**GBM has none**) → avoids overfitting
  - **Subsampling** rows and columns
  - **Parallelization**: trees still sequential, but **split search parallelized across features** (e.g. 4 cores → 4 feature groups)
  - **Built-in missing value handling** — sparsity-aware split finding; learns imputation direction; no explicit imputation needed (GBM can't)
  - **DMatrix**: optimized internal data structure (sparse, missing values, weights, low memory)
- sklearn wrappers: `xgb.XGBClassifier`, `xgb.XGBRegressor`.

---

## 6. LECTURE 11 — NLP PREPROCESSING `[L11-NLP]`

### 6.1 Natural Language & NLP `[L11-INTRO]`
- **Natural language**: how humans communicate; developed naturally through use, repetition, cultural transmission; **speech and text**.
- Why hard: **messy, highly ambiguous, changing/evolving, few rules**, often OK to break rules; humans use language well but are poor at formally describing its rules.
- **NLP**: any computer manipulation of natural language — from counting word frequencies to understanding utterances; automatic methods with NL as input/output; deep learning end-to-end systems.
- **Unstructured data** (speech/text) vs structured (tabular). Goal: make computers understand unstructured text and retrieve meaningful info.
- Ambiguity examples: "man on the hill with my telescope" (5 readings); "**can** you help me with the **can**?" (verb vs noun).
- Language processing is **non-deterministic**.
- Why difficult: language omits **common-sense** knowledge and keeps **ambiguities** assuming the listener resolves them. **"Ambiguity is a killer."**

### 6.2 Character Encoding `[L11-ENCODING]`
- **Encoding**: convert data from one format to another. **Character encoding**: text → binary numbers, for storage or network transfer.
- Importance in NLP: text representation (same char encoded differently), **multilingual** text, correct extraction/parsing/tokenization, consistency in training data.
- **Character set**: collection of representable characters (ASCII: A, B, 0, 1, @).
- **Encoding scheme**: how a character is represented in binary; follows a character set.
- **Code point**: decimal value of a character in a set (A = **65**); **atomic unit**; text = sequence of code points.

| | ASCII | UTF-8 |
|---|---|---|
| Origin | ASA, 1960s, US | Unicode Consortium |
| # chars | **128** (0–127) | All Unicode |
| Size | 7 bits used, stored in 8 (MSB = 0) | **Variable 1–4 bytes** |
| Languages | English only | Every language |
| Notes | Simple, small files | **ASCII-compatible** (any ASCII file is valid UTF-8), memory efficient, **self-synchronizing**, web de facto standard, HTML5 default |

- ASCII examples: 01000001 = 0x41 = **65 = 'A'**; 01100001 = 0x61 = **97 = 'a'** (⚠️ slide typo says 91); 00100000 = 0x20 = **32 = space**.
- **Unicode** = coded character set assigning unique code point to each char. **UTF** (Unicode Transformation Format) = encodings: **UTF-8, UTF-16, UTF-32**. UTF avoids fixed worst-case size for every char.
- UTF-8 leading bits indicate byte length: 0xxxxxxx (1 byte), 110xxxxx (2), 1110xxxx (3), 11110xxx (4); continuation bytes 10xxxxxx.
- HTTP header: `Content-Type: text/html; charset=UTF-8`.

### 6.3 NLP Libraries `[L11-LIBS]`
- NLTK, spaCy, Stanford CoreNLP, Gensim, Hugging Face Transformers.
- **NLTK**: oldest/most comprehensive Python NLP lib; **education & research tool, not usually production**; tokenization, stemming, lemmatization, POS, parsing, NER, classification, sentiment, chatbots. Run `nltk.download("popular")` first.
- **Hugging Face Transformers**: pretrained transformers (BERT, GPT); built on PyTorch & TensorFlow.

### 6.4 Preprocessing Pipeline `[L11-PIPELINE]`
- **No single fixed pipeline** — depends on use case.
- Importance of cleaning: **noise reduction, standardization, feature extraction**.

| Step | What |
|---|---|
| Lowercasing | Consistency, avoid duplicates |
| Tokenization | Split into tokens |
| Remove punctuation | Little semantic meaning |
| Remove stopwords | "the", "and", "is" |
| Stemming / Lemmatization | Reduce to base form (went→go, cats→cat, mice→mouse); bad stemming: unhappy→happy, dislike→like |
| Remove HTML tags / special chars | |
| Handle numbers | placeholder / remove / convert to text |
| Normalization | Expand contractions (don't→do not), abbreviations; remove accents/diacritics |
| Sentence segmentation | Split into sentences |
| Rare words / OOV | Replace with special token or ignore |
| Padding / truncating | Equal sequence lengths |

### 6.5 Tokenization `[L11-TOKEN]`
- Split text into **tokens** (building blocks of NL): **word, subword, character**.
- "a smarter boy": word → a | smarter | boy; subword → a | smart | er | boy; char → a | ' ' | s | m | a | r | t | e | r | ' ' | b | o | y.
- NLTK: `sent_tokenize()`, `word_tokenize()` (note "didn't" → "did", "n't").
- Remove punctuation: `w.isalpha()`; frequency: `FreqDist(words).most_common(10)`.
- Stopwords: `stopwords.words("english")`.
- **Zipf's law**: freq ∝ 1/rank.

### 6.6 POS Tagging `[L11-POS]`
- Tag each word with its **part of speech** (category with similar grammatical properties: noun, verb, adj, adv, pronoun, preposition, conjunction…).
- Needed for **syntactic and semantic analysis** (disambiguate "can").
- `nltk.pos_tag(tokens)` → list of (word, tag) tuples. `pos_tag(["Studying","Study"])` → [('Studying','VBG'), ('Study','NN')].

| Tag | Meaning | Tag | Meaning |
|---|---|---|---|
| DT | Determiner (a, the) | VB | Verb base |
| NN | Noun singular | VBD | Verb past |
| NNS | Noun plural | VBG | Gerund/present participle (walking) |
| NNP | Proper noun singular | VBN | Past participle |
| JJ / JJR / JJS | Adj / comparative / superlative | VBZ | 3rd person sing. present (is) |
| RB / RBR / RBS | Adverb / comp / superl | VBP | present non-3rd |
| PRP / PRP$ | Personal / possessive pronoun | MD | Modal (can, will) |
| IN | Preposition/subord. conj (on, of) | CC | Coordinating conj (and) |
| CD | Cardinal number | TO | "to" |
| WDT/WP/WRB | Wh-determiner/pronoun/adverb | UH | Interjection |

- Example: "A very beautiful young lady is walking on the beach" → A/DT very/RB beautiful/JJ young/JJ lady/NN is/VBZ walking/VBG on/IN the/DT beach/NN.

### 6.7 Named Entity Recognition `[L11-NER]`
- Tag entities with type: **PERSON, ORGANIZATION, LOCATION, GPE (geopolitical entity), DATE, TIME, MONEY**…
- **BIO notation**: **B** = beginning of entity, **I** = inside, **O** = outside/non-entity.
- Uses: news content classification, resume summarization, search engines, recommenders, medical records (structure data), financial news (trends).
- `nltk.ne_chunk(tagged_tokens, binary=False)` — needs **POS-tagged** input. binary=True → only says "NE" or not; binary=False → type detail.
- Pipeline: **Tokenize → POS tag → NER**. "Mr. Smith made a deal on a beach of Switzerland near WHO." → PERSON Mr., PERSON Smith, GPE Switzerland, ORGANIZATION WHO.
- "Chunker" = groups linguistic units by patterns/rules.

### 6.8 Stemming vs Lemmatization `[L11-STEM]`
| | Stemming | Lemmatization |
|---|---|---|
| How | **Truncate** suffixes (rule-based) | Find **dictionary** base form (lemma) |
| Context/POS | **No** | **Yes** (output depends on POS) |
| Output | May be non-word: studies→**studi** | Real word: studies→**study** |
| Speed/accuracy | **Faster, less accurate** | **Slower, more accurate** |
| NLTK | `PorterStemmer().stem(w)` (Porter 1980, suffix stripping) | `WordNetLemmatizer().lemmatize(w, pos='v')` |

- Porter: Study/Studying/Studies/Studied → studi, studi, studi, studi.
- Lemmatizer: **default POS = noun ('n')**; options n, v, a (adj), r (adv). am/is/are/was/were with pos='v' → **be**. Returns word unchanged if not in WordNet.

### 6.9 Appendix `[L11-APPX]`
- Levels of linguistic analysis: **Morphological, Lexical, Syntactic, Semantic, Discourse integration, Pragmatic**. Also Word Sense Disambiguation (WSD), POS.
- **Word cloud**: bigger font = more frequent. `WordCloud().generate(text)`; params max_words, stopwords, background_color, normalize_plurals (remove trailing s)…
- **LSA (Latent Semantic Analysis)**: find hidden term–concept relationships in documents; bag-of-words embedding; concept search & document categorization.

---

## 7. LECTURE 12 — TEXT REPRESENTATION & ML FOR NLP `[L12-TEXT]`

### 7.1 Bag of Words `[L12-BOW]`
- Represent text as collection of words with **counts**; **order ignored**.
- Steps: raw text → clean (punct/stopwords) → tokenize → build vocab → generate vocab with frequencies.
- Example: S1 "Jim and Pam traveled by bus", S2 "The train was late", S3 "The flight was full. Traveling by flight is expensive" → S3 has flight=2.
```python
from sklearn.feature_extraction.text import CountVectorizer
cv = CountVectorizer()                       # lowercase=True, token_pattern r"(?u)\b\w\w+\b" (2+ chars)
B = cv.fit_transform(sentences).toarray()   # sparse → dense
cv.vocabulary_ ; cv.get_feature_names_out()  # vocabulary sorted alphabetically
```
- Default token pattern drops 1-char tokens (e.g. "a", "I").
- Applications: NLP, information retrieval, document classification.
- **Limitations**: **no semantic meaning/context** ("The room is hot. However, it is cold outside" vs "The room is cold. However, it is hot outside" → **identical BoW**); **large vector size** for big vocab; needs **preprocessing**.

### 7.2 TF-IDF `[L12-TFIDF]`
- Measures how **relevant** a word is to a document in a collection = **TF × IDF**.
- **TF**: frequent in this doc → more relevant. **IDF**: frequent across *many* docs → just a common word, less relevant.
- Uses: document search/information retrieval, keyword ranking (Google SEO), text analysis.
- **Higher TF-IDF → rarer / more unique / more valuable term.**
- "a cute dog" example (descriptions: furry dog / cute doggo / angry doggo / wild dog): TFs equal; IDF of dog, a, the low → "**cute**" most discriminative.

**Slide formula**: W(t,d) = (TF(t,d)/M(d)) · log(N/DF(t))
- TF = count of t in d; M(d) = words in d; DF(t) = # docs containing t; N = # docs.
- **"cat" example**: TF=12, M=100 → 0.12; slide answer **0.8289** = 0.12 × **ln(10⁸/10⁵)** = 0.12 × ln(1000) = 0.12 × 6.908.
  - ⚠️ slide text says N=10,000,000 (10⁷) and DF=300,000; the 0.8289 answer actually uses N/DF = 1000 with **natural log**. With stated numbers: 0.12·ln(33.33)=0.421; 0.12·log₁₀(33.33)=0.183. **Show your log base & numbers on the exam.**

**sklearn TfidfVectorizer** (default smooth_idf=True, norm='l2')
- idf = ln((1+N)/(1+DF)) + 1 ; tfidf = count × idf; then L2-normalized rows unless `norm=None`.
- Example: ['This is the first document', 'This document is the second document'], norm=None:
  - vocab: document(0), first(1), is(2), second(3), the(4), this(5)
  - words in both docs: idf = ln(3/3)+1 = **1**; words in one doc: idf = ln(3/2)+1 = **1.405**
  - Row1: [1, 1.405, 1, 0, 1, 1]; Row2: [**2** (document ×2), 0, 1, 1.405, 1, 1]
- `TfidfTransformer` takes a BoW count matrix as input (used in IMDb pipeline).

### 7.3 Sentiment Analysis `[L12-SENT]`
- Aka **opinion mining**; classify **polarity** of documents by expressed opinions/emotions.
- **IMDb dataset**: **50,000** reviews; positive = **> 6 stars**, negative = **< 5 stars**.
- Procedure:
  1. **Data preprocessing**: load, explore, shuffle, format conversion, clean with **regex**
  2. **Linguistic processing**: tokenize with **PorterStemmer**, remove stopwords, **CountVectorizer** (BoW), **TfidfTransformer**
  3. **Model optimization**: select model (e.g. logistic regression), grid search, train & evaluate

### 7.4 Topic Modeling: NMF `[L12-NMF]`
- **Non-negative Matrix Factorization**: **unsupervised**; factorizes document-term matrix X ≈ **W·H** with all entries ≥ 0. Finds **latent topics**; exploratory analysis.
- Objective: min_{W>0, H>0} ‖X − WH‖²_F (Frobenius).
- **X** (docs × terms): Xᵢⱼ = frequency of word j in doc i.
- **W** = weights = **document-topic** matrix (rows = docs, cols = topics; unnormalized topic probabilities per doc).
- **H** = hidden = **topic-term** matrix (rows = topics, cols = words; word frequencies per topic).
- Gives **sparse, interpretable** factors; **depends on initialization**; no guarantee of meaningful factorization.
- "Art" of topic modeling: data scientist **infers topic meaning from top words in H**. Too many topics → sparsely related words; too few → not meaningful.
```python
from sklearn.decomposition import NMF
nmf = NMF(n_components=k)
W = nmf.fit_transform(X)      # document-topic
H = nmf.components_           # topic-term, shape (n_components, n_features)
```

---

## 8. LECTURE 13 — NEURAL NETWORKS `[L13-NN]`

### 8.1 History `[L13-HIST]`
| Year | Who | What |
|---|---|---|
| **1943** | **McCulloch & Pitts** | Boolean circuit model of neuron; **binary threshold unit**; step activation; **no learning**, binary inputs |
| **1949** | **Donald Hebb** | Hebbian learning: "**neurons that fire together, wire together**"; Δwᵢⱼ = α yⱼ xᵢ; **unsupervised, correlation-based, no error correction**; oldest synaptic learning theory |
| **1957** | **Frank Rosenblatt** (Cornell Aeronautical Lab) | **Perceptron**: weighted sum + bias → step function; **trainable** linear classifier; **real-valued inputs**; **supervised, error-driven** rule Δw = α(t−y)x |

- Perceptron vs M&P: **learning vs no learning**; **real-valued vs binary input**.
- Biology mapping: dendrites = inputs; synaptic efficiency = **weights**; soma = **summation**; axon = output/f; axon hillock ≈ activation function.

### 8.2 Activation Functions `[L13-ACT]`
- Transforms weighted sum into output; **nonlinearity** gives access to a richer hypothesis space (without it, stacked layers = one linear model).

| Function | Range | Notes |
|---|---|---|
| **Sigmoid** σ(z)=1/(1+e⁻ᶻ) | (0,1) | Probability output; **output layer for binary classification**. **Logistic regression = perceptron + sigmoid** |
| **Tanh** | (−1,1) | Zero-centered; **faster than sigmoid (higher derivative)**; 2-class classification |
| **ReLU** max(0,z) | [0,∞) | **Most used** (CNN/deep learning); few ops & cheap gradient; sparse (zeros skipped in GPU matmul; memory/cache efficient). Bad: negatives → 0 lose info ("dying"); good: large positives keep info |
| **Leaky ReLU** | (−∞,∞) | Small slope for negatives; fixes vanishing gradient/dead ReLU |
| **ELU** x if x>0 else α(eˣ−1) | (−α,∞) | Small negative values; fixes Leaky ReLU fixed slope & non-differentiability at 0 (**differentiable everywhere when α=1**); often beats ReLU/Leaky in deep nets |

### 8.3 Perceptron limits & MLP `[L13-MLP]`
- Training: feed samples, compute output, adjust w to minimize error e = y_target − y_predict.
- **Single perceptron only learns linearly separable functions — cannot learn XOR.**
- Fix: **multilayer perceptron (feedforward NN)** — compose perceptrons.
- Single-layer NN: one set of weights input→output. Multi-layer: hidden layer(s), series of nonlinear transforms.
- FFNN properties: input, ≥1 hidden, output layer; each unit a perceptron; **fully connected** to previous layer; values propagated **forward** by weighted sums.
- **Input layer is NOT counted** in # of layers (input + 1 hidden + output = "2-layer network").
- **Universal approximation theorem**: a **single hidden layer** with finitely many neurons can approximate any function — but **multiple hidden layers often learn better in practice**. Hidden layer stores internal **abstract representation**.

### 8.4 Training: Gradient Descent & Backprop `[L13-BACKPROP]`
- **Gradient**: vector pointing in direction of **max rate of increase**; GD moves **opposite** to it.
- **GD example**: f(x) = (x−3)², x₀ = 3.5, lr = 0.1, f'(x) = 2(x−3), x_{k+1} = x_k − 0.1·f'(x_k) → 3.4, 3.32, 3.256, 3.2048, 3.1638, 3.1311, 3.1049, 3.0839, 3.0671, **3.0537** (10 iters). Closed form: xₖ = 3 + 0.5·(0.8)ᵏ.
- **Backpropagation** steps:
  1. Forward pass of a sample
  2. Compute output error/loss, e.g. ½(t−y)² (loss/cost function = general term)
  3. Minimize with gradient descent: errors computed at **output first, then propagated backward** to update weights: Δwᵢⱼ = −α ∂Q/∂wᵢⱼ

| Variant | Gradient computed from | Update |
|---|---|---|
| **Batch GD** | All n samples | w := w − α Σ∇Qᵢ(w) |
| **Stochastic GD (SGD)** | **One** sample | w := w − α∇Qᵢ(w) |
| **Mini-batch GD** | Small batch | in between |

- From-scratch 2-layer net: ŷ = σ(W₂σ(W₁x+b₁)+b₂); 4 hidden units, 1 output; weights init `np.random.rand`. Each iteration = **feedforward + backpropagation**. Loss = SSE. Trained 1500 iterations → loss decreases monotonically.
- Chain rule: ∂L/∂W₂ = 2(y−ŷ)·σ'(v₂)·z ; ∂L/∂W₁ = 2(y−ŷ)·σ'(v₂)·W₂·σ'(v₁)·x. σ'(z) = σ(z)(1−σ(z)).

### 8.5 sklearn MLP `[L13-SK]`
```python
MLPClassifier(hidden_layer_sizes=(100,), activation='relu', solver='adam', alpha=0.0001, batch_size='auto', learning_rate='constant', learning_rate_init=0.001, max_iter=200)
```
- hidden_layer_sizes (20,15,20) = 3 hidden layers. activation: identity/logistic/tanh/**relu**. solver: lbfgs/sgd/**adam** (adaptive moment).
- **alpha = L2 regularization strength (small alpha → weaker regularization)**.
- batch_size 'auto' = min(200, n_samples). learning_rate schedule only for sgd; learning_rate_init for sgd/adam.

### 8.6 RNN `[L13-RNN]`
- Feedforward NN has **no memory**: same input → same output; fixed-size input & output vectors.
- **RNN**: loops; keeps **state (memory)** — saves intermediate calculations and reuses them as input next time; operates over **sequences** (input and/or output).
- hₜ = tanh(W_hh hₜ₋₁ + W_xh xₜ); yₜ = W_hy hₜ. Params: **W_hh, W_xh, W_hy**. h initialized to **zero vector**. tanh squashes to [−1,1].
- **Char-level language model**: input big text → output probability of next char. "hello" with vocab {h,e,l,o}: **one-hot (1-of-k)** encoding [1000],[0100],[0010],[0001]; output 4-D confidence vector per step.
- Hemingway "The Sun Also Rises" (362,239 chars, 84 unique): 100 iters gibberish → 1000 iters sentence structure/quotes → thousands → short direct dialog.
- **Limitation**: **long-term dependencies** — large gap between relevant info and prediction point → RNN fails to connect (→ LSTM). "The clouds are in the *sky*" = short gap, fine.

---

## 9. COMPARISON TABLES `[COMPARE]`

### Supervised vs Unsupervised in this course
| Unsupervised | Supervised |
|---|---|
| PCA, K-means, DBSCAN, hierarchical, NMF, Hebbian learning, t-SNE, autoencoder | SVM, ensembles (RF, AdaBoost, GBM, XGBoost), perceptron, MLP, sentiment classifier, filter/wrapper feature selection |

### Bagging vs Boosting
| | Bagging (RF) | Boosting (AdaBoost, GBM, XGB) |
|---|---|---|
| Training | **Parallel / independent** | **Sequential** |
| Data | Bootstrap samples | AdaBoost: reweighted samples; GBM: residual targets |
| Reduces | **Variance** | **Bias** |
| Base learners | Strong/unstable (deep trees) | **Weak** (stumps, shallow trees) |
| Combining | Equal majority vote/average | **Weighted** vote/sum |
| Overfit risk | Low | Higher (outliers) |

### AdaBoost vs GBM vs XGBoost
| | AdaBoost | GBM | XGBoost |
|---|---|---|---|
| Focus mechanism | Reweight misclassified samples | Fit negative gradient (residuals) | Same as GBM + 2nd-order |
| Resampling | Yes (weights) | **No** | Row/col subsampling |
| Regularization | — | **None** | **Explicit** |
| Missing values | — | Needs imputation | **Built-in** |
| Parallel | No | No | Split-finding parallel |
| Loss | Exponential | Any differentiable (MSE, log-loss) | Any + Hessian |

### PCA vs Feature Selection vs NMF
| | Feature selection | PCA | NMF |
|---|---|---|---|
| Output | Subset of original features | New uncorrelated linear combos | Non-negative parts (topics) |
| Interpretable | **Yes** | Low | **Yes** (sparse, additive) |
| Uses target | Supervised versions do | **No** | No |
| Constraint | — | Orthogonal directions | Non-negativity |

### Stemming vs Lemmatization → see §6.8. ASCII vs UTF-8 → §6.2. K-means vs DBSCAN vs Hierarchical → §4.1.

### Pipeline vs ColumnTransformer
| Pipeline | ColumnTransformer |
|---|---|
| **Sequential** chain of steps | **Parallel** transforms on different column subsets |
| Same columns, multiple transforms | Different transforms per column group, then concatenate |

### BoW vs TF-IDF
| BoW | TF-IDF |
|---|---|
| Raw counts | Counts weighted by rarity across docs |
| Common words dominate | Down-weights common words, boosts discriminative ones |
| CountVectorizer (int) | TfidfVectorizer (float, L2-normed by default) |

---

## 10. TRAPS & SLIDE QUIRKS `[TRAPS]`
1. **SVM C** — slide 33 says "large C → strong regularization"; standard/sklearn: regularization ∝ 1/C. Large C = small margin, fits training data hard → overfit risk. Small C = wide margin, more violations, often generalizes better.
2. **Margin** = 2/‖w‖ (total), 1/‖w‖ each side. Maximize margin = **minimize** ‖w‖.
3. **Soft voting example** — correct p(class1) = 0.42 (slide typo 0.4/0.06). Answer still class 0.
4. **TF-IDF "cat" example** — 0.8289 uses natural log of 1000; stated numbers inconsistent. Show work.
5. **ASCII 'a'** = 97 decimal (0x61), not 91.
6. **PCA** doesn't use the target → may not pick class-separating directions. sklearn PCA **centers but doesn't scale**.
7. **Filter methods ignore feature interactions** (univariate).
8. **Bagging cannot fix bias**; boosting reduces bias.
9. **Ensemble beats individuals only if ε < 0.5 and errors independent.**
10. **k-means is nondeterministic**; hierarchical is deterministic. DBSCAN does **not** need k.
11. **k-means++ default n_init = 1**; random init n_init = 10.
12. **Input layer not counted** in NN layer count.
13. **Single perceptron can't do XOR.**
14. **Lemmatizer default POS = noun** → `lemmatize("was")` stays "was"; with pos='v' → "be".
15. **NER needs POS tags first** (ne_chunk takes tagged tokens).
16. **BoW loses word order** — "hot/cold" sentences identical.
17. **CountVectorizer default drops single-char tokens** and lowercases.
18. **RandomForest = per-split** feature sampling; **Bagging = per-tree**.
19. **BaggingClassifier default n_estimators = 10**, RF = 100.
20. **GBM F₀** = mean (regression) or log-odds (classification), not zero.
21. **SVC multiclass** is OvO internally; OvO count = K(K−1)/2.
22. **Precision vs recall**: cancer screening → recall; spam filter → precision.
23. **AUC 0.5 = random**, not 0.
24. **Silhouette range is [−1, 1]**, higher better; elbow uses SSE.
25. **MLP alpha** = L2 strength (bigger alpha = stronger regularization) — opposite direction from SVM C.

---

## 11. LIKELY ESSAY / SHORT ANSWER Qs `[ESSAY]`

**Q: Why does SVM maximize the margin, and what are support vectors?**
A: Many hyperplanes separate the data; the max-margin one is farthest from the nearest points of both classes, giving better generalization/robustness. Margin = 2/‖w‖, so we minimize ½‖w‖² s.t. yᵢ(w·xᵢ+b) ≥ 1 — a convex QP with a unique global optimum. Support vectors are the training points on (or inside, for soft margin) the margin; only they have nonzero Lagrange multipliers, so only they determine w = Σaᵢyᵢxᵢ. Moving other points doesn't change the boundary.

**Q: Explain the kernel trick.**
A: Nonlinearly separable data can become linearly separable after mapping φ to a higher-dim space. The SVM dual depends on data only through dot products, so we replace xᵢ·xⱼ with K(xᵢ,xⱼ) = φ(xᵢ)·φ(xⱼ), computing similarity in the high-dim space without ever computing φ. Examples: polynomial, RBF, sigmoid.

**Q: Explain the role of C in soft-margin SVM.**
A: Slack ξᵢ lets points violate the margin; C weights the penalty CΣξᵢ. Large C → violations costly → narrow margin, fit training data tightly (overfit risk). Small C → cheap violations → wider margin, more misclassification tolerated, often better generalization. 0 ≤ αᵢ ≤ C.

**Q: Why is accuracy misleading? What to use instead?**
A: With imbalanced classes (5% birds), always predicting the majority gives 95% accuracy but finds no positives. Use precision (FP cost), recall (FN cost), F1, ROC/AUC, or PR curve/AP (better for heavy imbalance).

**Q: Explain PCA steps and when to standardize.**
A: Standardize → covariance matrix → eigen-decomposition → sort eigenvectors by eigenvalue → keep top d (scree/cumulative variance) → project z = Wᵀx. Standardize when features have different units/scales; don't when variance magnitudes carry meaning or small-variance features are pure noise. Use training mean/std on new data.

**Q: Pros/cons of PCA?**
A: Pros: easy, speeds up learning, reduces overfitting, de-noises, removes multicollinearity, enables visualization. Cons: PCs hard to interpret, information loss, ignores the target (max variance ≠ max class separation), scale-sensitive, outlier-sensitive, linear only.

**Q: Filter vs wrapper vs intrinsic feature selection.**
A: Filter = statistics between each feature and target (correlation, ANOVA, chi², MI); model-independent, fast, univariate (ignores interactions). Wrapper = evaluate subsets by training models (RFE); model-dependent, expensive, captures interactions. Intrinsic = selection during training (decision trees, Lasso).

**Q: What is the curse of dimensionality?**
A: As dimensions grow, space volume grows exponentially, data becomes sparse, and many samples are needed for good estimates (2¹⁰⁰ binary inputs). Leads to overfitting and intractable algorithms; distances become less meaningful (affects DBSCAN). Fix: feature selection, PCA, regularization, cross-validation.

**Q: Describe k-means and its weaknesses; how to pick k.**
A: Random init k centroids; E-step assign points to nearest centroid; M-step move centroid to mean; repeat until stable. Minimizes SSE. Weaknesses: must choose k, sensitive to init (nondeterministic; fix with k-means++/multiple n_init), assumes spherical similar-size/density clusters, sensitive to outliers. Pick k with elbow (SSE) and silhouette (highest average).

**Q: DBSCAN core/border/noise; when prefer over k-means?**
A: Core: ≥ MinPts within ε. Border: fewer but within ε of a core. Noise: neither. Prefer DBSCAN for arbitrary shapes, unknown k, outliers present. Avoid for high-dim data or clusters of very different density.

**Q: Why do ensembles work? Calculate ensemble error.**
A: If base classifiers are independent with error ε < 0.5, majority vote is wrong only when > half are wrong — a binomial tail that shrinks with n. n=11, ε=0.25 → 0.034 vs 0.25 individually.

**Q: Bagging vs boosting; bias/variance.**
A: Bagging trains independent models on bootstrap samples and averages → reduces variance (not bias). Boosting trains weak learners sequentially, each focusing on prior errors (reweighting in AdaBoost, residuals/negative gradients in GBM) → reduces bias; can overfit outliers.

**Q: Random forest vs bagging with trees.**
A: RF adds random feature subsets at each split (per-split), increasing diversity and decorrelating trees; Bagging chooses features once per tree (and by default uses all features). RF only uses decision trees; BaggingClassifier accepts any base estimator.

**Q: How does gradient boosting work? Why "gradient"?**
A: Start with constant F₀ (mean / log-odds). Each round compute pseudo-residuals = negative gradient of loss w.r.t. current prediction (y−ŷ for MSE), fit a tree to them, add it with a learning rate: Fₘ = Fₘ₋₁ + γhₘ. It's gradient descent in function/output space rather than parameter space.

**Q: What makes XGBoost "extreme"?**
A: Engineering improvements over GBM: second-order (gradient + Hessian) optimization, explicit regularization on tree complexity, row/column subsampling, parallel split finding, built-in sparsity-aware missing value handling, efficient DMatrix.

**Q: Why is NLP hard?**
A: Language is ambiguous, messy, evolving, few strict rules, and relies on omitted common-sense knowledge; humans resolve ambiguity from context ("can you help me with the can?", telescope sentence). Processing is non-deterministic.

**Q: UTF-8 vs ASCII.**
A: ASCII: 128 chars, 7-bit (stored in 8 bits, MSB 0), English only, simple. UTF-8: variable 1–4 bytes encoding of all Unicode code points; backward compatible with ASCII; memory efficient; self-synchronizing; web standard.

**Q: Describe a typical NLP preprocessing pipeline.**
A: Lowercase → remove HTML/special chars → tokenize (sentence/word) → remove punctuation & stopwords → normalize (contractions, accents) → stem or lemmatize → (POS tag / NER as needed) → vectorize (BoW / TF-IDF) → model. No single fixed pipeline; depends on task.

**Q: Stemming vs lemmatization.**
A: Stemming truncates suffixes with rules, ignoring context — fast but can produce non-words (studies→studi). Lemmatization uses a dictionary (WordNet) and POS to return the real base word (studies→study, was→be with pos='v') — slower but accurate.

**Q: BoW limitations and how TF-IDF helps.**
A: BoW ignores order/context/semantics, has huge sparse vectors, and common words dominate. TF-IDF down-weights words appearing in many documents (low IDF) and highlights discriminative terms, but still ignores order/semantics.

**Q: Explain NMF for topic modeling.**
A: Factor the non-negative document-term matrix X ≈ WH (W: document-topic, H: topic-term), minimizing Frobenius error with W, H ≥ 0. Unsupervised; non-negativity yields additive, sparse, interpretable topics; analyst names topics from top words in H; choose number of topics carefully; init-dependent.

**Q: Sentiment analysis procedure (IMDb).**
A: 50k reviews labeled pos/neg → preprocess (load, shuffle, regex clean) → tokenize + Porter stem, remove stopwords → CountVectorizer → TfidfTransformer → logistic regression (grid search) → evaluate.

**Q: Hebbian vs perceptron learning.**
A: Hebbian (1949): Δw = αyx, unsupervised, correlation-based, no error signal. Perceptron (1957): Δw = α(t−y)x, supervised, error-driven, real-valued inputs, trainable linear classifier (vs McCulloch–Pitts 1943 fixed binary threshold unit).

**Q: Why nonlinear activations? Why can't a perceptron do XOR?**
A: Without nonlinearity, stacked layers collapse to one linear transform. XOR isn't linearly separable, and a single perceptron is a linear separator; an MLP with a hidden layer solves it. Universal approximation: one hidden layer can approximate any function, though deeper nets often learn better.

**Q: Explain backpropagation.**
A: Forward pass → compute loss → use chain rule to compute ∂L/∂w starting at the output layer and moving backward → update w := w − α∂L/∂w (batch, stochastic, or mini-batch GD) → repeat.

**Q: What is an RNN and its limitation?**
A: Network with a loop that keeps a hidden state: hₜ = tanh(W_hh hₜ₋₁ + W_xh xₜ), yₜ = W_hy hₜ, so outputs depend on prior sequence (memory). Used for sequences, e.g. char-level language models. Limitation: long-term dependencies — struggles when relevant info is far back (motivates LSTM).
