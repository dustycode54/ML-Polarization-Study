# Implementation Plan

This is the step-by-step build plan for the project described in [../overview.md](../overview.md). Phases are listed in dependency order. Steps inside a phase that have different owners can run in parallel.

---

## Team Roles

Teams of three must document each member's responsibilities (see [../requirements.md](../requirements.md)). Work is divided **by pipeline stage**. Everyone writes the report sections for their own stage.

| Role | Member | Owns | Expanded-scope extension | Report sections (lead) |
|---|---|---|---|---|
| **A — Data & Features** | _name_ | Data collection, cleaning, merging, feature engineering, data tests | **Change over time 2008–2024**, **Clustering method comparison** (DBSCAN, hierarchical) | 3. Data Collection, 4. Processing & Feature Engineering |
| **B — Modeling & Analysis** | _name_ | PCA, K-means, classifiers, evaluation, SHAP, outlier analysis | **Extra models** (SVM, MLP) | 5. Model Development, 6. Polarization Analysis |
| **C — App, Hosting & Report** | _name_ | Streamlit app, deployment, repo hygiene, demo video, report assembly, AI-usage log | — | 1. Description, 7. Showcase, 8. Conclusions, 9. AI Usage |

Why it is split this way: A's data work is front-loaded, so A takes the two extensions that reuse the dataset once it is finished. B's core modeling is the largest single block, so B takes only the model extension. C starts the app skeleton early with placeholder data and replaces it with real model outputs when they are ready.

**Expanded scope (team-of-3 requirement):** the three extensions above go beyond the two-person baseline. Each one gets its own subsection in the report.

---

## Hand-off Contracts

Agreeing on these file formats early lets all three members work in parallel. **Do not change a contract without telling the other two.**

| File | Producer | Consumers | Contents |
|---|---|---|---|
| `data/processed/pa_county_year.csv` | A | B, C | One row per county per election year. Columns: `fips`, `county`, `year`, feature columns, `dem_votes`, `rep_votes`, `total_votes`, `margin` (R% − D%, two-party), `winner` (`R`/`D`), `abs_margin` |
| `data/processed/data_dictionary.md` | A | All | Each column: name, description, source, ACS table/variable code, units, transform applied |
| `models/classifier.joblib` | B | C | Fitted sklearn `Pipeline` (preprocessing + best classifier). `predict_proba` on a DataFrame with the feature columns |
| `models/cluster_pipeline.joblib` | B | C | Fitted `Pipeline` (year aligner → scaler → PCA → KMeans). `predict(df)` → cluster id; `[:-1].transform(df)` → PC scores. Input: dataset rows with `year`, or feature-only rows (treated as 2024) |
| `outputs/county_results.csv` | B | C | `fips`, `county`, `year`, `actual_winner`, `pred_winner`, `p_rep`, `cluster`, `cluster_name`, `pc1`, `pc2`, `is_outlier`, `outlier_reason` |
| `outputs/shap_values.csv` | B | C | `fips`, `year`, one SHAP column per feature (`MODEL_FEATURES`). Explains `classifier.joblib` in its raw units (log-odds of R for LR); `metrics.json["shap"]` has the units and `base_value` |
| `outputs/metrics.json` | B | C | Per model (`models.<name>`): `best_params`, `grid_cv` / `nested_cv` mean ± std of every `SCORING` metric, `seed_robustness`, `temporal_holdout`, pooled out-of-fold `oof` scores, `confusion_matrix_oof`, `curves_oof` (ROC and PR-for-D points). Top level: `final_model`, `final_model_rule`, `final_model_if_extra_eligible`, `headline_metric`, `shap`, `capacity` (Phase 6 train-vs-CV gaps and validation curves). Phase 6 adds `svm_linear`, `svm_rbf`, `mlp` to `models` |
| `outputs/temporal/*.csv` | A | B, C | Margin shifts, flips and cluster migration per county |
| `outputs/outliers/outlier_flags.csv` | B | C | One row per county-year: every Phase 9 flag (`confident_miss`, `high_residual`, `cluster_vote`, `far_centroid`, `dbscan_noise`), `residual`, `centroid_distance`, `n_flags`, `is_outlier`, `outlier_reason`. `persistent_outliers.csv` in the same folder: one row per persistent outlier with type, SHAP drivers and explanation |
| `outputs/cluster_comparison/cluster_methods.csv` | A | B, C | One row per county-year: `fips`, `county`, `year`, `kmeans`, `hierarchical`, `hierarchical_name`, `dbscan` (−1 = noise), `dbscan_noise` (0/1). Method scores, ARI and crosstab in the same folder |

Use `random_state=42` everywhere so results can be reproduced.

---

## Phase 0 — Project Setup  *(all, led by C)*

- [x] **0.1** Create the folder structure from overview §6: `data/raw`, `data/processed`, `notebooks`, `src/{data,features,models,analysis}`, `app`, `models`, `outputs`, `tests`.
- [x] **0.2** Add `.gitignore`: `.DS_Store`, `__pycache__/`, `.venv/`, `.ipynb_checkpoints/`, `.env` (Census API key), and `data/raw/` if files are large (commit the download script instead).
- [x] **0.3** Create a virtual environment and `requirements.txt` with pinned versions: `pandas`, `numpy`, `scikit-learn`, `xgboost`, `shap`, `matplotlib`, `seaborn`, `plotly`, `streamlit`, `requests`, `joblib`, `pytest`, `jupyter`.
- [x] **0.4** Each member requests a free **Census API key** (api.census.gov/data/key_signup.html) and stores it in `.env` as `CENSUS_API_KEY`.
- [x] **0.5** Agree on a Git workflow: a feature branch per task, a PR to `main`, and one other member reviews before merging.
- [x] **0.6** Update `README.md` with the project title, one-paragraph summary, setup instructions, and placeholders for the app link and video link.
- [x] **0.7** Confirm the repo is **public** (5% of the grade).
- [x] **0.8** Create `docs/implementation/ai_usage.md` and start logging right away (C maintains it; everyone adds entries).

**Done when:** a fresh clone followed by `pip install -r requirements.txt` works for all three members.

---

## Phase 1 — Data Collection  *(A)*

Target elections: **2008, 2012, 2016, 2020, 2024**, which gives 67 counties × 5 = **335 rows**.

- [x] **1.1 Election results** — `src/data/download_elections.py`
  - Download MIT Election Data + Science Lab *County Presidential Election Returns 2000–2024* (Harvard Dataverse).
  - Filter to `state_po == "PA"` and the target years. Keep the `TOTAL` mode rows, or sum the modes if a year is broken out by vote mode.
  - Compute the two-party `margin = (R − D) / (R + D) × 100`, `winner`, and `abs_margin`.
  - Check against official PA Department of State totals for 2–3 counties.
- [x] **1.2 ACS demographics/economics** — `src/data/download_acs.py`
  - Use the Census API, ACS 5-year, county level, `for=county:*&in=state:42`.
  - **Year alignment:** match each election to the ACS 5-year release ending in that year (2012→2012, 2016→2016, 2020→2020, 2024→2024). County-level ACS 5-year data starts with the **2009** release, so use 2009 for the 2008 election and note this in the report.
  - Candidate variables (A confirms the exact codes in the data dictionary):
    - Population `B01003_001E`; median age `B01002_001E`
    - Educational attainment `B15003_*` → % bachelor's or higher (age 25+)
    - Race/ethnicity `B03002_*` → % white non-Hispanic, % Black, % Hispanic
    - Median household income `B19013_001E`; poverty `B17001_*` → % below poverty
    - Housing tenure `B25003_*` → % owner-occupied; median home value `B25077_001E`
    - Foreign-born `B05002_*`; veterans `B21001_*`
    - Industry `C24030_*` → % manufacturing, % agriculture/mining
  - Dollar amounts are nominal. Either adjust for inflation (CPI) or use them only within a single year, and document the choice.
- [x] **1.3 Unemployment** — `src/data/download_bls.py`: BLS LAUS annual average county unemployment rate for each election year.
- [x] **1.4 Land area & rural–urban codes** — Census Gazetteer county land area (for density); USDA ERS Rural–Urban Continuum Codes (2013 edition for 2008–2016, 2023 edition for 2020–2024).
- [x] **1.5** Save every raw pull to `data/raw/` with the source and download date in its filename or a `SOURCES.md`.

**Done when:** every source is downloaded by a script (not by hand) and can be re-run.

---

## Phase 2 — Cleaning, Merging & Feature Engineering  *(A, with B reviewing the feature list)*

- [x] **2.1** `src/data/build_dataset.py`: merge all sources on `fips` (5-digit string, zero-padded) and `year`.
- [x] **2.2** Data validation tests in `tests/test_dataset.py`:
  - exactly 67 counties per year, 5 years, 335 rows
  - no duplicate (`fips`, `year`)
  - no missing values in feature or target columns (or they are imputed and documented)
  - percentages fall within [0, 100]; margins fall within [−100, 100]
- [x] **2.3** Feature engineering — `src/features/build_features.py`
  - Convert counts to **percentages** so counties of different sizes are comparable.
  - `log_pop`, `log_density` (population / land area), `log_income`.
  - `pop_change_pct` against the previous election year's population.
  - Rural–urban code as an ordinal (1–9) and/or a `metro` flag.
- [x] **2.4** **Exclude** past vote margins from the main feature set (leakage rule, overview §3). A may add `prev_margin` as a separate column for the temporal extension only, clearly named.
- [x] **2.5** Write `data/processed/data_dictionary.md`.
- [x] **2.6** EDA notebook `notebooks/01_eda.ipynb`:
  - class balance per year (D vs R counts)
  - histograms of features (decide which to log-transform)
  - **correlation heatmap**, flagging feature pairs with |r| > 0.85 as redundant
  - boxplots of each feature split by winner
  - a **representative sample table** (5–10 counties: Philadelphia, Allegheny, a suburban county, a college county, rural counties) for report §3
- [x] **2.7** Freeze the feature list together with B. Record each feature's justification (needed for report §4). *Frozen in [feature_freeze.md](feature_freeze.md); B signed off 2026-12-06.*

**Done when:** `pa_county_year.csv` and the data dictionary are committed, the tests pass, and B has signed off on the feature list.

---

## Phase 3 — Preprocessing Pipeline & Feature Selection  *(B)*

- [x] **3.1** `src/features/preprocess.py`: build a `ColumnTransformer` (numeric → `SimpleImputer(median)` + `StandardScaler`; ordinal → passthrough or scaled) and wrap it in a `Pipeline` so it can be reused by every model.
- [x] **3.2** **CV strategy:** `StratifiedGroupKFold(n_splits=5)` with `groups=fips`, so no county appears in both train and test. Write one helper `get_cv()` and use it everywhere.
- [x] **3.3** Feature selection comparison (L7), in `notebooks/02_feature_selection.ipynb`:
  - unsupervised: drop the redundant features found in 2.6
  - filter: `SelectKBest(f_classif)` and `mutual_info_classif`, reporting the ranked scores
  - wrapper: `RFE(LogisticRegression)`
  - intrinsic: random-forest importances
  - put the rankings side by side in one table and pick the final set (or keep all features if the models are regularized)
  - *Decision:* the 15-feature `REDUCED_FEATURES`, exported as `MODEL_FEATURES` in `src/features/preprocess.py`. It scored best for LR and RF averaged over 10 CV seeds and removes the collinear pairs.
- **Notes for Phases 4–9:** build every model with `make_pipeline(estimator, MODEL_FEATURES)` and evaluate it with `get_cv()` + `groups=fips`. The headline score is `PR_AUC_D` (PR-AUC for the D minority class), because PR-AUC for R is about 0.98 for any model. Use the shared `SCORING` dict. Never use `make_scorer(..., pos_label=0)`: sklearn's multi-metric scorer cache ignores `pos_label` and silently inverts the other scores (see the comment in `preprocess.py`; `tests/test_preprocess.py` guards it).

---

## Phase 4 — Unsupervised: PCA & K-means  *(B)*

- [x] **4.1** `src/analysis/pca.py`: standardize → `PCA()` on all features.
  - **Scree plot** and **cumulative explained variance**. Choose `n_components` at about 80–90%.
  - **Loadings table / biplot**: interpret and name PC1 and PC2.
  - Scatter of PC1 vs PC2 colored by actual winner (report figure).
- [x] **4.2** Decide which year(s) to cluster. Recommended: cluster the **2024 rows** for the main "county types", then apply the same fitted pipeline to the other years (used in Phase 7).
- [x] **4.3** `src/analysis/cluster.py`: `Pipeline([scaler, PCA(n), KMeans(init="k-means++", n_init=50, random_state=42)])`.
  - Run k = 2…10 and plot the **elbow (inertia)** and **average silhouette** curves. Choose k and justify it.
  - Write a **profile for each cluster** (feature means), give each cluster a name (e.g. "Urban core", "Collar suburb", "College town", "Rural", "Post-industrial"), and record its win rate and mean margin.
  - Map the clusters on a PA county map.
  - *Result* ([notebooks/03_pca_clustering.ipynb](../../notebooks/03_pca_clustering.ipynb)): 5 PCs (86% of variance). PC1 = "Urbanicity" (52%), PC2 = "Economic distress" (16%). **k = 3**: it has the best silhouette after the trivial k = 2, and it is the largest k whose partition is identical across K-means seeds (k = 5 changes with the seed). The types are **Rural & small-town** (40 counties, all R), **Suburban & exurban** (16, pooled R+7) and **Urban & metro core** (11, pooled D+21).
- [x] **4.4** Save `models/cluster_pipeline.joblib`, and write `cluster`, `cluster_name`, `pc1`, `pc2` into `outputs/county_results.csv`.
  - `python -m src.analysis.cluster` writes both, plus `outputs/cluster_profiles.csv`. Later phases add their columns with `src.analysis.results.update_county_results`, which keeps the other columns.
  - **Year alignment:** statewide levels drift a lot between elections (2020 unemployment is +8.5 SD on the 2024 scale). The pipeline therefore z-scores each feature within its year and rescales it to 2024 (`YearAligner`) before applying the 2024 clusters. A county's type in an earlier year is its position *relative to PA that year*. After alignment, only 5 counties change type across 2008–2024 (input for 7.3).

---

## Phase 5 — Supervised Classification  *(B)*

Target: `winner` (binary). Main training set: all 5 years stacked, grouped CV by county.

- [x] **5.1** `src/models/train.py` trains each model inside the shared preprocessing pipeline with `GridSearchCV(cv=get_cv(), scoring=SCORING, refit="pr_auc_d")`, because PR-AUC (for the D minority class) is the better score when classes are this imbalanced:
  - **Logistic Regression** (L1 and L2; `C` grid; `class_weight="balanced"`)
  - **Decision Tree** (`max_depth` 2–5, `min_samples_leaf`; balanced)
  - **Random Forest** (`n_estimators`, `max_depth`, `max_features`; balanced)
  - **Gradient Boosting** and **XGBoost** (`learning_rate`, `n_estimators`, `max_depth`; `scale_pos_weight` for XGB)
  - *(optional)* soft `VotingClassifier` of LR + RF + GBM
  - sklearn 1.8+ deprecates `penalty`, so L1 vs L2 is `l1_ratio` ∈ {1, 0}. `GradientBoostingClassifier` has no class weights (its ranking scores are unaffected).
  - Besides the grid score, every model is scored with **nested CV** (the grid search re-run inside each outer fold), because the grid score is about 0.07 optimistic for LR and XGBoost. Nested CV is the honest number. A **10-seed** re-run of the CV checks that the ranking does not depend on one fold split.
- [x] **5.2** Baselines for comparison: majority class (always "R") and an LR on PCA components only.
  - Always-R: PR-AUC(D) 0.19. LR on 5 PCs: 0.876 nested on seed 42 (the best single number), but 0.852 averaged over 10 fold seeds, below LR, the ensemble and XGBoost. Its seed-42 result came from that fold split.
- [x] **5.3** `src/models/evaluate.py`: for each model, report the CV mean ± std of accuracy, precision, recall, F1, ROC-AUC and PR-AUC; plot the confusion matrix, ROC curve and PR curve. Save the numbers to `outputs/metrics.json` and the figures to `outputs/figures/`.
  - Figures: `clf_comparison.png`, `clf_roc_pr.png`, `clf_confusion_matrices.png`. Curves and confusion matrices use pooled out-of-fold predictions (`outputs/oof_predictions.csv`).
  - Nested PR-AUC(D): ensemble 0.833, LR 0.818, GB 0.812, XGB 0.786, RF 0.752, tree 0.643. Fold SDs are 0.11–0.22, because each test fold has about 13 D county-years from only 3–4 counties.
- [x] **5.4** **Temporal holdout check:** train on 2008–2020 and test on 2024, reporting the same metrics. This shows whether the model generalizes to a new election.
  - LR: ROC-AUC 0.98, PR-AUC(D) 0.93, and all 9 D counties found. All 7 errors are R counties predicted D (Bucks, Berks, Northampton, Erie, Luzerne, Monroe, Cumberland): the model lags the 2016–2024 rightward shift.
- [x] **5.5** Interpretability (`src/models/interpret.py`):
  - LR standardized coefficients (sign and size of each effect)
  - plot of the shallow decision tree (`plot_tree`) for human-readable rules
  - **SHAP** summary plot for the best tree model, plus per-county SHAP values → `outputs/shap_values.csv`
  - Top LR effects: farming/mining share (towards R, OR 4.3 per SD), foreign-born share, density, education (towards D) and age (towards R). `pct_veterans`, `pct_manufacturing` and `pct_hispanic` have the opposite sign from their simple correlation with R wins (collinearity suppression); flag this in the report's causation discussion. The tree's first split is foreign-born ≤ 4.4%.
  - `shap_values.csv` explains the **final model** (LR, log-odds units; `base_value` is in `metrics.json["shap"]`), so it matches what the app predicts. The tree-model SHAP plot uses gradient boosting (the best tree model by nested PR-AUC).
- [x] **5.6** Choose the final model (balancing PR-AUC and interpretability), refit it on all data, and save `models/classifier.joblib`.
  - *Rule* (`choose_final`): the most interpretable model within one standard error of the best nested PR-AUC(D). **Logistic regression (L2, C = 0.3, balanced)** is within 1 SE of the ensemble. It is also first on the 10-seed average and on the 2024 holdout.
  - `county_results.csv` `pred_winner` / `p_rep` are **out-of-fold** predictions, so Phase 9 outliers are not hidden by memorization. Out-of-fold accuracy is 92.5% (25 of 335 wrong), and 60 of 64 D county-years are found.
  - Write-up: [notebooks/04_classification.ipynb](../../notebooks/04_classification.ipynb).

---

## Phase 6 — Extra Models: SVM & MLP  *(B — extension)*

- [x] **6.1** `SVC(probability=True, class_weight="balanced")`: compare linear and RBF kernels and grid-search `C` and `gamma` (L8). Note that large `C` gives a narrower margin and a higher risk of overfitting.
  - sklearn 1.9 deprecates `SVC(probability=True)`, so `train.extra_candidates` uses its replacement, `CalibratedClassifierCV(SVC(class_weight="balanced"), method="sigmoid", ensemble=False)`, which is the same Platt scaling. Linear and RBF are separate models (`svm_linear`, `svm_rbf`).
  - Tuned: linear `C = 0.01` (a very soft margin); RBF `C = 1`, `gamma = 0.01` (the widest kernel in the grid, so the boundary is almost linear).
- [x] **6.2** `MLPClassifier`: small architectures only (e.g. `(16,)`, `(32, 16)`), `alpha` grid (L2 regularization), `early_stopping=True`, inputs scaled (L13). Discuss the overfitting risk with only about 335 rows.
  - Grid: `(16,)`, `(32,)`, `(32, 16)` × `alpha` 0.001–1. Even `(16,)` has 273 weights, more than the ~270 rows in a training fold. Early stopping needed a 20% validation split and a patience of 50 epochs: with the defaults every fold stopped after about 12 epochs, at PR-AUC(D) 0.28.
  - `alpha = 10` was dropped from the grid. It collapses the network to a near-constant `p_rep` that ranks counties worse than chance, yet it won 2 of 5 inner searches by noise (nested PR-AUC(D) 0.60 ± 0.40). The capacity curve still shows it.
- [x] **6.3** Add both models to the comparison table and curves in `metrics.json`, using the same CV and the same metrics.
  - They go through the same grid search, nested CV, 10-seed check, 2024 holdout and out-of-fold curves as Phase 5. Nested PR-AUC(D): linear SVM 0.862, RBF SVM 0.860, MLP 0.822 (LR 0.818). Over 10 fold seeds: LR 0.908, ensemble 0.902, XGBoost 0.889, RBF SVM 0.877, linear SVM 0.871, MLP 0.815. The SVMs' seed-42 lead does not hold.
  - **Final model unchanged (LR).** `choose_final` only considers Phase 5 models. If the SVMs were eligible, the linear SVM's seed-42 score would raise the 1-SE cut-off just above LR and the rule would pick the ensemble, a reaction to fold noise. Recorded as `final_model_if_extra_eligible` in `metrics.json`. *Needs B's review.*
- [x] **6.4** Report discussion: did the extra model capacity help on a dataset this small? Compare with the bias/variance discussion in L10.
  - `src/models/capacity.py` → `clf_capacity_curves.png` and `metrics.json["capacity"]`: train-vs-CV gaps for every model, and validation curves for SVM `C`/`gamma` and MLP `alpha`/size. Write-up: [notebooks/05_extra_models.ipynb](../../notebooks/05_extra_models.ipynb).
  - **No.** Every step towards more flexibility raised the training score and lowered (or did not change) the score on new counties. RBF `gamma = 3` fits the training folds perfectly and scores 0.61; SVM `C = 100` drops to 0.75. The best SVMs are the ones that act like linear models. Tree ensembles have the largest train–CV gaps (0.15–0.19); LR, the SVMs and the MLP 0.03–0.07. The effective sample is 67 counties (18 ever D), not 335 rows.

---

## Phase 7 — Change Over Time 2008–2024  *(A — extension)*

- [x] **7.1** `src/analysis/temporal.py`: per county, compute the margin in each year, the **shift** between consecutive elections, the total shift 2008→2024, and whether the county **flipped** (and in which year).
- [x] **7.2** Statewide polarization trend: the std. dev. of county margins, the count of landslide counties (|margin| > 20), and the mean |margin| per year. Line chart for the report.
- [x] **7.3** **Cluster migration:** apply `cluster_pipeline.joblib` to each year's features to see which counties changed "type" over time, shown as a Sankey diagram or transition table.
- [x] **7.4** **What predicts the shift?** Regress or correlate the 2008→2024 margin shift on the 2008-baseline features (e.g. education, manufacturing share). This is not leakage, because the target is the *change*, not the level. Keep the method simple (correlation and a ridge/LR model) and report it descriptively.
- [x] **7.5** Save the outputs to `outputs/temporal/` (contract above) for the app.

---

## Phase 8 — Clustering Method Comparison  *(A — extension)*

- [x] **8.1** **Hierarchical (agglomerative)** on the same scaled PCA features: Ward linkage, plus a **dendrogram** of all 67 counties labeled by name (good report figure). Cut it at the same k as K-means.
  - `src/analysis/cluster_compare.py` clusters the 2024 PC scores from `cluster_pipeline.joblib`, so all three methods see the same space. Ward ids are matched to the K-means ids (Hungarian on the crosstab) so the Phase 4 names apply. → `outputs/figures/cluster_dendrogram.png` (branch colour = Ward, label colour = K-means).
  - Ward: 38 / 19 / 10. It agrees with K-means on 64 of 67 counties (ARI 0.87): **Perry** and **Union** move rural → suburban, **Monroe** urban → suburban.
- [x] **8.2** **DBSCAN**: tune `eps` with a k-distance plot and try `min_samples` 3–5. Counties labeled **noise** are a second, independent outlier signal for Phase 9.
  - **`eps = 3.0`, `min_samples = 4`**: the knee of the 4-distance curve, and the only `eps` on the grid where the noise set is the same for every `min_samples` 3–5. → `cluster_kdistance.png`, `dbscan_grid.csv`.
  - **DBSCAN finds one cluster** (62 counties) plus **5 noise**: Philadelphia, Cameron, Centre, Monroe, Pike. Every `eps` ≥ 2.75 gives one cluster: the counties are a continuum with no density gap between the K-means types.
  - Other years: 1-NN to the 2024 counties (hierarchical) and "within `eps` of a 2024 core county" (DBSCAN); both reproduce the 2024 labels. Noise in ≥ 4 of 5 elections: Philadelphia, Cameron, Centre, Forest. `dbscan_noise` per county-year is in `cluster_methods.csv` for 9.2.
- [x] **8.3** Compare the methods: silhouette score for each, an **adjusted Rand index** between the label sets, and a crosstab of K-means vs hierarchical. Discuss deterministic vs non-deterministic methods, cluster shapes, and outlier handling (L9).
  - Silhouette: K-means 0.336, Ward 0.326, DBSCAN undefined (one cluster). ARI: K-means–Ward 0.87, either vs DBSCAN < 0.1. ARI with the 2024 winner: 0.29 / 0.27 / 0.17. → `method_scores.csv`, `method_ari.csv`, `kmeans_vs_hierarchical.csv`, `cluster_methods_pca.png`.
  - Determinism: K-means with a single random start reproduces the saved partition in only 1 of 10 seeds (ARI down to 0.31); `n_init = 50` is what makes it stable. Ward and DBSCAN are deterministic.
  - **Conclusion:** the three types are robust to the method, but they summarize a rural–urban continuum rather than separate groups. Write-up: [notebooks/06_cluster_comparison.ipynb](../../notebooks/06_cluster_comparison.ipynb).

---

## Phase 9 — Outlier Analysis  *(B, with input from A's Phase 8)*

- [x] **9.1** **Model-based:** flag county-years where the model was confident (`p_rep` > 0.8 or < 0.2) but wrong, plus the top residuals by |actual − predicted probability|.
  - `src/analysis/outliers.py`, on the **out-of-fold** `p_rep` from Phase 5. `confident_miss`: 14 county-years (9 counties). `high_residual` (top 5%): 17; it adds three near-misses (Luzerne 2016, Northampton 2016, Berks 2020).
- [x] **9.2** **Cluster-based:** flag counties whose vote differs from the majority of their K-means cluster, counties in the top ~5% of distance to their centroid, and DBSCAN noise points.
  - `cluster_vote` uses the cluster majority *in that election* (Urban & metro core D every year, the other two R): 32 county-years, mostly the D collar suburbs. `far_centroid` (top 5%, PC space, all years pooled): 17. `dbscan_noise` from Phase 8: 22.
  - The model and cluster signals pick out different counties: they coincide in only 8 county-years, and the profile signals (distance, noise) never coincide with a model miss.
- [x] **9.3** Merge the flags into `is_outlier` and `outlier_reason` in `county_results.csv`.
  - `is_outlier` = any signal (0/1); `outlier_reason` lists them in plain words for the app. **66 of 335** county-years, 19 counties. Every flag, the residual and the centroid distance are in `outputs/outliers/outlier_flags.csv`.
- [x] **9.4** For each persistent outlier, look at its SHAP explanation and write a 2–3 sentence qualitative explanation (e.g. university, union history, commuter suburb). This becomes a table in report §6.
  - Persistent = flagged in ≥ 3 of 5 elections: **13 counties**, each assigned a type. **Model miss** (vote differs from what demographics predict): Cumberland, Luzerne, Berks. **Cluster misfit** (predicted correctly, but votes unlike its K-means type): Bucks, Chester, Montgomery, Northampton, Lackawanna. **Extreme profile** (unusual county, predicted correctly): Philadelphia, Cameron, Forest, Centre, Monroe.
  - Mean SHAP drivers and the explanations (`EXPLANATIONS` in `outliers.py`) → `outputs/outliers/persistent_outliers.csv`; figures `outlier_pca.png`, `outlier_shap.png`. Write-up and report table: [notebooks/07_outliers.ipynb](../../notebooks/07_outliers.ipynb).
  - Main finding: the real misses are the 2016 realignment (counties whose vote moved right more than their demographics), which the features cannot see because they exclude partisan history. Cluster misfits show that the K-means types separate urbanicity, not education. Forest's 14% Black share comes from a state prison (a data-quality note). *The explanations use outside context and need B's review.*

---

## Phase 10 — Streamlit Web App  *(C)*

C can start **10.1–10.2 during Phases 1–2** using a mock `county_results.csv`.

- [x] **10.1** `app/streamlit_app.py`, with multipage layout in `app/pages/`. Load the models with `@st.cache_resource` and the CSVs with `@st.cache_data`.
  - `streamlit_app.py` is the router (`st.navigation`, so the sidebar shows readable page names); the home map is `app/home.py`, the other six pages are in `app/pages/`. Shared loaders, colors, feature labels and the live SHAP helper are in `app/common.py`, which also puts the repo root on `sys.path` (`cluster_pipeline.joblib` unpickles `src`'s `YearAligner`).
  - The app only reads the hand-off files; it never retrains. A county chosen on any page (or clicked on the map) is remembered across pages.
- [x] **10.2** **County map** (home page): Plotly choropleth using the Plotly county GeoJSON filtered to PA FIPS `42xxx` (already saved as `data/processed/pa_counties.geojson`, `id` = fips). A selector colors the map by actual winner / predicted winner / margin / cluster / outlier flag, with a year selector.
  - Also P(R). Hover shows margin, actual vs predicted, P(R), type and outlier reason; clicking a county links to its profile and what-if. Headline tiles: R/D county counts, statewide two-party margin, out-of-fold accuracy, outlier count, plus a table of that year's misses.
- [x] **10.3** **County profile:** a county dropdown → key features compared with the state median, actual vs predicted result, `p_rep`, cluster name, outlier flag and reason, and a SHAP bar chart for that county.
  - Adds the county's margin 2008–2024, each feature's percentile among the 67 counties, and the Phase 9 explanation for the 13 persistent outliers. Density and income are shown in natural units.
- [x] **10.4** **What-if predictor** (this is the **inference requirement**): start from a selected county's features, adjust sliders for the top 5–6 features, and show `classifier.predict_proba` updating live.
  - Sliders for the 6 features with the largest standardized coefficients (ag & mining, foreign-born, veterans, density, bachelor's, median age), the other 9 in an expander, and a reset button. Shows P(R) with its change from the county's real features, the predicted winner, and a live SHAP chart: for the logistic regression, SHAP = `coef × (z − mean z)`, which matches `shap_values.csv` to 1e-5 (tested). Defaults to Erie, a close county, so the prediction flips with small changes.
- [x] **10.5** **Cluster explorer:** PC1/PC2 scatter colored by cluster (hover shows the county name), the cluster profile table, and the K-means vs hierarchical vs DBSCAN comparison.
  - The scatter can be colored by K-means, Ward or DBSCAN noise, for any year, with the winner as the marker shape. Method scores, ARI matrix, K-means vs Ward crosstab, dendrogram and k-distance figures.
- [x] **10.6** **Over time:** a line chart of a selected county's margin over the years, the statewide polarization trend, and a list of flipped counties.
  - Up to 8 counties against the median county; trend tiles with sparklines; a map of the 2008→2024 shift; flipped counties; the 2008→2024 type transition table; correlations of the shift with 2008 features.
- [x] **10.7** **Model comparison:** the metrics table from `metrics.json` and the ROC/PR curve images.
  - Table switchable between nested CV, grid CV, pooled out-of-fold and temporal holdout, with the train − CV gap. Interactive out-of-fold ROC and PR(D) curves for up to 4 models, the final model's confusion matrix, why LR was chosen, and the report figures.
- [x] **10.8** An "About / Method" page with a short explanation, the data sources, and a correlation-vs-causation disclaimer.
  - Also the ecological fallacy, limitations (small imbalanced sample, no political history, ACS error in small counties, one state) and an ethics note.
- [ ] **10.9** **Deploy to Streamlit Community Cloud** from the public GitHub repo (`main` branch, `app/streamlit_app.py`). Make sure the model files and outputs are committed and small enough. Test the public URL in a private browser window and add it to the README.
  - Ready to deploy: every file the app reads is committed (models 24 KB, outputs and figures about 4.4 MB), and `tests/test_app.py` runs every page from a fresh clone with no `data/raw/` or `.env`. **Still to do (needs a Streamlit account):** share.streamlit.io → *Create app* → this repo, branch `main`, main file `app/streamlit_app.py`, *Advanced settings* → Python 3.13. Then test the URL logged out and put it in the README.
  - `tests/test_app.py` (`streamlit.testing.v1.AppTest`): every page runs without an exception, the profile and what-if pages work for several counties, every map layer and year renders, moving a what-if slider changes the prediction, and the live SHAP matches the saved values.

**Done when:** a classmate can open the public URL and use every page without errors.

---

## Phase 11 — Report, Video & Submission  *(all, assembled by C)*

- [ ] **11.1** Each member drafts their report sections (see the Roles table). Figures come from `outputs/figures/`.
- [ ] **11.2** Section 6 (Polarization Analysis) must cover every required bullet: the polarization definition, contributing factors, top features, intuitive vs surprising findings, **dataset bias**, **ML limitations**, **correlation vs causation** (and the ecological fallacy), and **ethics**.
- [ ] **11.3** Include a **Team Roles & Expanded Scope** section that restates the roles table and summarizes the three extensions (required for teams of 3).
- [ ] **11.4** Section 9 AI Usage: compile it from `ai_usage.md` (tools, tasks, extent of involvement).
- [ ] **11.5** **Demo video (1–2 min):** map → county profile → what-if slider changing the prediction → clusters → over time. Script it, record the screen, and link it in the README and the report.
- [ ] **11.6** Code-quality pass (20% of the grade): docstrings and comments explaining the design, no dead notebook cells, every script runnable from the README instructions.
- [ ] **11.7** Final checklist:
  - [ ] the repo is public and opens from a logged-out browser
  - [ ] the README has the app URL, video link and report link
  - [ ] the report is in `docs/final_deliverables/`
  - [ ] the app URL works
  - [ ] **each** member submits the repo link on Canvas individually

---

## Dependency Summary

```
Phase 0 ─► Phase 1 ─► Phase 2 ─┬─► Phase 3 ─► Phase 4 ─┬─► Phase 5 ─► Phase 6
                               │                       ├─► Phase 7 (needs 4.4)
                               │                       └─► Phase 8 ─┐
                               │                     Phase 5 + 8 ───┴─► Phase 9
   Phase 10.1–10.2 (mock data) ┘  ......................................─► Phase 10.3+ ─► Phase 11
```

**Critical path:** data (A) → feature freeze → modeling (B) → `county_results.csv` → app (C) → video. If Phase 1 slips, everything else slips with it, so A should flag data problems early.
