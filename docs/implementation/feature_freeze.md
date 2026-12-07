# Feature Freeze (Step 2.7)

The frozen model inputs for Phases 3–9. The code source of truth is `FEATURES` in [`src/features/build_features.py`](../../src/features/build_features.py), and column definitions are in [`data/processed/data_dictionary.md`](../../data/processed/data_dictionary.md). Evidence comes from [`notebooks/01_eda.ipynb`](../../notebooks/01_eda.ipynb).

**Status:** frozen. Proposed by A on 2026-12-06. **B sign-off:** ☑ 2026-12-06

Do not change this list without telling the other two members (hand-off contract).

## Candidate features (18)

"SMD" is the standardized mean difference (mean in R-won counties − mean in D-won counties) / SD, pooled over 2008–2024. It is a bivariate association, not a causal effect.

| # | Feature | Group | Why it is included | SMD (R − D) |
|---|---|---|---|---|
| 1 | `pct_bachelors` | Education | The education gap is the strongest documented divide in recent elections | −1.50 |
| 2 | `pct_white_nh` | Race | Racial composition is a long-standing predictor of vote choice | +1.51 |
| 3 | `pct_black` | Race | Concentrated in Philadelphia and Delaware counties; a core D constituency | −1.29 |
| 4 | `pct_hispanic` | Ethnicity | Growing in Lehigh, Berks and Lancaster; tests whether Hispanic share still predicts D | −0.97 |
| 5 | `pct_foreign_born` | Immigration | A marker of metro diversity and immigrant gateways | −1.80 |
| 6 | `median_age` | Age | Older, aging counties lean R | +1.15 |
| 7 | `pct_veterans` | Population | Military ties; associated with R in national studies | +0.77 |
| 8 | `log_pop` | Size | County size; logged because raw population has skew 3.1 | −1.46 |
| 9 | `log_density` | Urbanicity | The urban–rural divide; logged because raw density has skew 6.9 | −1.58 |
| 10 | `pop_change_pct` | Growth | Growing vs. shrinking counties (the "left behind" hypothesis) | −0.62 |
| 11 | `log_income` | Economy | Median household income in constant 2024 dollars | −1.03 |
| 12 | `pct_poverty` | Economy | Tests whether economic hardship predicts the vote | +0.01 |
| 13 | `unemployment_rate` | Economy | Labor-market conditions in the election year (BLS) | +0.11 |
| 14 | `pct_manufacturing` | Industry | Post-industrial / Rust Belt hypothesis | +0.74 |
| 15 | `pct_ag_mining` | Industry | Farming and extraction economies (incl. natural gas) | +1.23 |
| 16 | `pct_owner_occupied` | Housing | Homeownership: a suburban/rural vs. renter-heavy urban signal | +1.21 |
| 17 | `log_home_value` | Housing | Wealth and cost of living (constant 2024 dollars) | −1.18 |
| 18 | `rucc` | Urban–rural | USDA ordinal 1–9; adds metro *adjacency*, which density alone misses | +1.03 |

Poverty and unemployment barely separate the classes (|SMD| < 0.15), but they stay in the list. A null result for economic hardship is a substantive finding for report §6, and dropping them because of how they relate to the target would be selection on the outcome.

## Redundancy (unsupervised selection, |r| > 0.85)

The first three pairs stay above the cutoff in every individual year, not just pooled. `pct_white_nh` ~ `pct_foreign_born` ranges from −0.82 to −0.91 by year, so it falls just below the cutoff in 2008–2016. The suggested drops are `REDUNDANT_FEATURES`, which leaves **15 features** (`REDUCED_FEATURES`):

| Drop | Redundant with | r | Reason to keep the other |
|---|---|---|---|
| `log_pop` | `log_density` | +0.93 | Density is the urban–rural measure and is more associated with the target |
| `log_home_value` | `log_income` | +0.89 | Income is the standard economic measure |
| `pct_white_nh` | `pct_black`, `pct_foreign_born` | −0.87, −0.86 | It is close to 100 − (minority shares); the specific shares are easier to interpret |

Phase 3.3 compares this reduced set with the filter (`SelectKBest`, mutual information), wrapper (`RFE`) and intrinsic (random forest) rankings, and picks the final set. Regularized models may keep all 18.

**Phase 3.3 outcome:** the classifiers use these 15 features (`MODEL_FEATURES` in `src/features/preprocess.py`). Over 10 CV seeds they had the best mean PR-AUC (D) for both LR (0.907 vs 0.894 for all 18) and RF (0.844 vs 0.829). A `log1p` of the minority shares did not help. See [`notebooks/02_feature_selection.ipynb`](../../notebooks/02_feature_selection.ipynb).

## Excluded on purpose

- **Past vote margins** (`temporal_prev_margin`) are excluded because of leakage (overview §3). They are used for the Phase 7 temporal extension only. `tests/test_dataset.py` enforces that no vote-derived column is in `FEATURES`.
- **`metro`** (RUCC 1–3) is excluded because it is a coarsened copy of `rucc`. It is kept in the dataset for display and grouping.
- **Unlogged `population`, `density` and dollar columns** are excluded because they duplicate the logged features. They are kept for display in the app.

## Known caveats (for the report)

- `pop_change_pct` for 2008 is imputed with the county's own 2008→2012 change, because no ACS county release exists before 2009. The 2009→2012 interval is 3 years; later intervals are 4.
- The 2008 rows use the 2009 ACS release (2005–2009 survey period).
- RUCC uses the 2013 edition for 2008–2016 and the 2023 edition for 2020–2024, so a code change between 2016 and 2020 can reflect the new edition rather than real change.
- The minority shares stay right-skewed after conversion to percentages. Phase 3 can test `log1p` variants for the linear models.
