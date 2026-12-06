# Project Overview — Pennsylvania County Political Polarization

**Course:** CMPSC 445 — Final Project (theme: *Polarization*)
**Team size:** 3
**Source documents:** [requirements.md](requirements.md), [class_contents.md](class_contents.md)

---

## 1. Research Question

> **Which demographic and economic factors predict how a Pennsylvania county votes, and which counties are outliers?**

Pennsylvania is a useful place to study this. It is a perennial swing state, but almost all of that "swing" comes from a few large Democratic metro counties set against a large number of Republican rural and small-town counties. The state as a whole is close. Most individual counties are not. That gap between a competitive state and lopsided counties is the polarization we want to measure and explain.

### Objectives

1. **Predict** each county's presidential vote outcome from demographic and economic features alone, without using past vote history as an input.
2. **Explain** which features drive the prediction (model coefficients, tree importances, SHAP).
3. **Segment** counties into data-driven "types" with K-means clustering on PCA-reduced features.
4. **Identify outliers**: counties that vote differently from what their profile or cluster predicts.
5. **Deliver** a hosted web app where a user can explore counties, see predictions and clusters, and adjust inputs to see how the predicted outcome changes.

### Why it matters

- Shows whether partisan divides follow structural conditions (education, density, income, industry) or something those conditions don't capture.
- The outlier counties are the most interesting part of the analysis. They suggest where local factors (history, unions, colleges, commuter ties) override the statewide pattern.
- Gives a reproducible, non-partisan method. The project does not take a political position; it describes patterns in the data.

---

## 2. Defining and Measuring Polarization

| Concept | Measure used in this project |
|---|---|
| County partisanship | Two-party margin = (R% − D%) for the presidential race |
| **Classification target** | **Binary:** county winner (R / D). **Optional 3-class:** Safe R / Competitive / Safe D (e.g. margin beyond ±15 pts = safe) |
| County-level polarization | Absolute margin \|R% − D%\|. Higher means more one-sided |
| Statewide polarization | Spread (std. dev.) of county margins; share of counties with landslide (>20 pt) margins; change across elections |
| Outlier | A county whose actual result disagrees with a confident model prediction, **or** that votes unlike the other counties in its K-means cluster |

---

## 3. Data

**Unit of analysis:** Pennsylvania county (67 counties, FIPS 42001–42133).

| Source | Variables | Notes |
|---|---|---|
| MIT Election Data + Science Lab, *County Presidential Returns 2000–2024* | Votes by party → margin, winner | Target variable |
| U.S. Census Bureau, *American Community Survey 5-year* (via `census` API or data.census.gov) | Population, age, race/ethnicity, educational attainment, median household income, poverty rate, homeownership, foreign-born %, veteran %, industry mix | Main feature source |
| Census decennial / land area | Population density | Strong urban–rural signal |
| BLS *Local Area Unemployment Statistics* | Unemployment rate | Economic condition |
| USDA ERS *Rural–Urban Continuum Codes* | Metro / non-metro classification (1–9) | Ordinal feature |
| (Optional) Center for Rural PA, BEA | Per-capita income, sector employment | Enrichment |

### Small-sample problem (important)

A single election gives only **67 rows**, and only a small minority of PA counties vote Democratic, so the classes are **heavily imbalanced**. Planned mitigations:

- **Stack multiple elections** (e.g. 2008, 2012, 2016, 2020, 2024) with the matching ACS release for each year. That gives roughly 335 rows. Use **grouped cross-validation by county** (`GroupKFold`) so the same county never appears in both train and test.
- Use **stratified** splits and `class_weight='balanced'`.
- Report **precision, recall, F1, ROC-AUC and PR-AUC**, not accuracy alone. (A model that always predicts "R" would already score above 80% accuracy.)
- Keep models simple and regularized; prefer cross-validation over a single holdout split.

### Leakage rule

Prior-election margins are **not** used as features in the main model. They would predict the outcome almost perfectly and answer nothing about *why*. They may appear in a separate baseline for comparison only.

---

## 4. Methodology

The pipeline below maps each step to the course lecture it comes from.

```
Raw data ──► Clean & merge on FIPS ──► Feature engineering ──► StandardScaler
                                                                   │
                         ┌─────────────────────────────────────────┼──────────────────────────┐
                         ▼                                         ▼                          ▼
                    PCA (L7)                                Supervised models           Feature selection (L7)
                         │                                  (L9 LR, L10 trees/ensembles)  filter / RFE / intrinsic
                         ▼                                         │
                 K-means (L9) ──► county "types"                   ▼
                         │                                 Evaluation (L8 metrics)
                         └──────────────► Outlier analysis ◄───────┘
                                                 │
                                                 ▼
                                         Web app (inference)
```

### 4.1 Preprocessing & Feature Engineering (Lecture 7, 9)

- Merge all sources on county FIPS and year; check for missing values (`SimpleImputer` if needed).
- Convert counts to **rates/percentages** so large and small counties are comparable (e.g. % bachelor's+, % white non-Hispanic, % age 65+).
- **Log-transform** skewed variables (population, density, income).
- Engineered features: population density, change in population since last census, % employed in manufacturing / agriculture, rural–urban code.
- Build everything in an sklearn **`Pipeline` + `ColumnTransformer`** (numeric → impute + scale; categorical/ordinal → encode) so train/test preprocessing is identical and the whole thing can be saved with `joblib` for the app.
- **Feature selection** (compare the three families from L7):
  - *Unsupervised:* drop highly correlated, redundant features (correlation heatmap).
  - *Filter:* `SelectKBest` with `f_classif` (ANOVA) and `mutual_info_classif`.
  - *Wrapper:* `RFE` with logistic regression.
  - *Intrinsic:* decision-tree / random-forest feature importances.

### 4.2 PCA (Lecture 7)

- **Standardize first.** PCA is scale-sensitive, and sklearn's PCA centers the data but does not scale it.
- Choose the number of components from a **scree plot** and a **cumulative explained variance** threshold (~80–90%).
- Uses:
  1. **Input to K-means.** Reduces noise and multicollinearity before clustering.
  2. **2-D visualization** of all counties (PC1 vs PC2, colored by actual winner).
  3. **Optional model input.** Compare logistic regression on raw features vs. on PCs. Because PCA ignores the target, PCs may not be the most class-separating directions, and that comparison is worth reporting.
- Interpret loadings (e.g. PC1 ≈ an "urban / educated / diverse" axis).

### 4.3 Clustering — County Types (Lecture 9)

- **K-means** (`init='k-means++'`, multiple `n_init`, fixed `random_state`) on the PCA-reduced features.
- Choose *k* with the **elbow method (SSE/inertia)** and **average silhouette score**. Expect roughly 3–6 types (e.g. *Urban core*, *Suburban*, *College town*, *Rural*, *Post-industrial*).
- Clustering is **unsupervised**: vote outcome is *not* an input. After clustering, compare each cluster's voting pattern to see whether the "types" line up with partisanship.
- Optional comparison: DBSCAN (finds noise points directly) or hierarchical clustering (dendrogram of counties).

### 4.4 Classification Models (Lectures 8–10)

| Model | Why include it | Interpretability |
|---|---|---|
| **Logistic Regression** (L1/L2 regularized) | Baseline; coefficients give direction and strength of each factor | High |
| **Decision Tree** (shallow, `max_depth` 3–4) | Human-readable rules ("if % bachelor's > X and density > Y → D") | High |
| **Random Forest** (bagging, L10) | Reduces variance; stable feature importances | Medium |
| **Gradient Boosting / XGBoost** (boosting, L10) | Usually the most accurate model; reduces bias | Medium (use SHAP) |
| *(Optional)* **VotingClassifier** (soft) | Combines LR + RF + GBM | Low |
| *(Optional)* **SVM** (L8) | Comparison point for a margin-based classifier | Low–Medium |

- **Hyperparameter tuning:** `GridSearchCV` inside grouped / stratified CV.
- **Evaluation (L8):** confusion matrix, precision, recall, F1, ROC curve + AUC, PR curve + AP (the PR curve matters more here because the classes are imbalanced).
- **Explainability:** LR coefficients, tree feature importances, **SHAP** values (introduced in the L7 appendix) for global and per-county explanations.

### 4.5 Outlier Analysis

A county is flagged as an outlier if it meets either test:

1. **Model-based:** the model's predicted probability strongly disagrees with the actual result (e.g. P(R) > 0.8 but the county voted D), or the predicted margin residual is large.
2. **Cluster-based:** the county votes differently from most of its K-means cluster, or sits far from its cluster centroid.

For each flagged county, look at its SHAP explanation and give a short qualitative reason (e.g. a university, union history, commuter suburb of a neighboring state's metro).

---

## 5. Web Application

**Stack (proposed):** Python + **Streamlit** (or Flask), Plotly for maps and charts, model loaded from a saved `joblib` pipeline. Hosted on Streamlit Community Cloud or Render.

**Features:**

- **County map:** PA choropleth colored by actual result, predicted result, or cluster type.
- **County profile:** pick a county and see its features, predicted probability, actual result, cluster, SHAP explanation, and outlier flag.
- **"What-if" predictor:** sliders for key features (education, density, income, …) that update the predicted vote probability live. This satisfies the "model used for inference" requirement.
- **Cluster explorer:** PCA scatter plot of counties colored by cluster, with a summary profile of each cluster.
- **Model comparison page:** metrics table and ROC/PR curves.

---

## 6. Repository Layout (proposed)

```
ML-Polarization-Study/
├── data/
│   ├── raw/              # downloaded source files (or download script only)
│   └── processed/        # merged county-year dataset
├── notebooks/            # EDA, PCA, clustering, modeling experiments
├── src/
│   ├── data/             # download + clean + merge scripts
│   ├── features/         # feature engineering, preprocessing pipeline
│   ├── models/           # training, tuning, evaluation, saving
│   └── analysis/         # clustering, outliers, SHAP
├── app/                  # Streamlit/Flask web app
├── models/               # saved .joblib pipelines
├── docs/
│   ├── overview.md       # this file
│   ├── requirements.md
│   ├── implementation/   # design notes, AI-usage log
│   └── final_deliverables/  # report, video link
├── requirements.txt
└── README.md
```

---

## 7. Mapping to Report Requirements

| Report section (weight) | Where it comes from in this project |
|---|---|
| 1. Description of Project (5%) | §1 research question, objectives, why PA |
| 3. Data Collection (10%) | §3 sources, collection scripts, row/feature counts, sample table |
| 4. Processing & Feature Engineering (10%) | §4.1 preprocessing, engineered features, selection results, §4.2 PCA |
| 5. Model Development (10%) | §4.4 inputs/outputs, algorithms, CV metrics, model comparison |
| 6. Polarization Analysis (10%) | §2 definitions, top features, clusters, outliers, bias, correlation vs causation, ethics |
| 7. Showcase (5%) | §5 web app screenshots + 1–2 min video |
| 8. Discussion & Conclusions (5%) | Findings, challenges (small n, imbalance), course concepts used, future work |
| 9. AI Usage (5%) | Running log in `docs/implementation/ai_usage.md` |

**Grading weights to keep in mind:** Report 70% · Code 20% · Web hosting 5% · GitHub (public, complete) 5%.

---

## 8. Discussion Points to Prepare (Report §6)

- **Correlation ≠ causation.** Education level *predicts* vote choice. It does not *cause* it. County-level patterns also cannot be applied to individuals (the **ecological fallacy**).
- **Dataset bias:** ACS estimates have large margins of error in small rural counties; the counties differ hugely in size (Philadelphia vs. Cameron County), and the result is only as good as the election-year feature alignment.
- **Limitations:** small *n*, imbalanced classes, features that change slowly while votes can swing quickly, and missing factors such as candidate effects, turnout, and media.
- **Ethics:** the model could be misused for targeting or stereotyping communities. Present results descriptively; do not label counties normatively.
- **Intuitive vs surprising:** we expect the urban–rural and education divides to dominate. Anything that goes against that is worth highlighting.

---

## 9. Milestones

| # | Milestone | Output |
|---|---|---|
| 1 | Data collection & merge | `data/processed/pa_counties.csv` + data dictionary |
| 2 | EDA & feature engineering | EDA notebook, correlation heatmap, final feature list |
| 3 | PCA + K-means | Scree plot, elbow/silhouette plots, cluster profiles |
| 4 | Classification models | Tuned LR / tree / RF / GBM, metrics table, SHAP |
| 5 | Outlier analysis | Ranked outlier list with explanations |
| 6 | Web app | Hosted app connected to the saved pipeline |
| 7 | Report, video, repo cleanup | Final report, 1–2 min demo, public repo check |

**Roles:** Divided by pipeline stage. **A:** data & features. **B:** modeling & analysis. **C:** app, hosting & report. All three write report sections. See [implementation/implementation_plan.md](implementation/implementation_plan.md) for the full roles table.

**Expanded scope (team of 3):** change over time 2008–2024, extra models (SVM, MLP), and a clustering method comparison (DBSCAN, hierarchical).

**Ongoing:** keep the AI-usage log updated throughout the project rather than writing it at the end.
