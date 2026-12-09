"""About / Method (step 10.8): what the project does, the data sources and
the limits on what the results can be used to claim."""

import streamlit as st

from common import page_header

page_header("About this project", "CMPSC 445 final project: Pennsylvania county political polarization, 2008–2024.")

st.markdown("""
### Question
Which demographic and economic factors predict how a Pennsylvania county votes for president, and which
counties are outliers? Pennsylvania is close statewide, but most of its 67 counties are not: in 2024,
54 of them were decided by more than 20 points.

### Method
1. **Data.** One row per county per election (67 counties × 5 elections = 335 rows), with 18 structural
   features: education, race and ethnicity, foreign-born share, age, veterans, population and density,
   population change, income, poverty, unemployment, industry mix, home ownership and value, and the
   USDA rural-urban code. **No past vote history** is used, so the model has to predict from who lives in a
   county, not from how it voted before.
2. **County types.** PCA reduces the features to five components; K-means (k = 3) groups the counties into
   *Rural & small-town*, *Suburban & exurban* and *Urban & metro core*. Ward hierarchical clustering and
   DBSCAN check that the types do not depend on the method.
3. **Classifiers.** Logistic regression, a decision tree, random forest, gradient boosting, XGBoost, a soft
   voting ensemble, linear and RBF SVMs and an MLP, compared with grouped, nested cross-validation (a
   county's five elections always share a fold). Logistic regression was chosen as the final model: it is
   within one standard error of the best and the easiest to interpret.
4. **Explanations.** SHAP values show how much each feature pushed a county's prediction toward R or D.
5. **Outliers.** Counties are flagged when the model was confidently wrong, when they vote unlike their
   cluster, or when their profile is unusual (far from the cluster centre, or DBSCAN noise).
6. **Change over time.** Margin shifts, flips, the statewide polarization trend and which 2008 features
   predict the 2008 → 2024 shift.

### Data sources
| Source | Used for |
|---|---|
| [MIT Election Data + Science Lab](https://electionlab.mit.edu/data), County Presidential Returns 2000–2024 (Harvard Dataverse) | Votes, margins, winners |
| [U.S. Census Bureau, ACS 5-year estimates](https://www.census.gov/programs-surveys/acs) (2009, 2012, 2016, 2020, 2024 releases) | Demographic, economic and housing features |
| [BLS Local Area Unemployment Statistics](https://www.bls.gov/lau/) | County unemployment rate in each election year |
| [Census Gazetteer files](https://www.census.gov/geographies/reference-files/time-series/geo/gazetteer-files.html) | Land area (for population density) |
| [USDA ERS Rural-Urban Continuum Codes](https://www.ers.usda.gov/data-products/rural-urban-continuum-codes) (2013, 2023) | Rural-urban code |
| Plotly county GeoJSON (U.S. Census cartographic boundaries) | Map outlines |

Dollar amounts are converted to 2024 dollars with the BLS CPI-U. Full details: `data/processed/data_dictionary.md`
in the [GitHub repository](https://github.com/dustycode54/ML-Polarization-Study).
""")

st.warning("""
**Correlation is not causation.** The models find features that *go along with* how counties vote. They do
not show that any feature *causes* a vote. Raising a county's education level on the What-If page shows how
the model responds, not what would happen to real voters.

**The ecological fallacy.** Every number here describes a county, not a person. A county with a high share
of college graduates that votes Democratic does not mean its college graduates voted Democratic. Berks
County is an example: a heavily Latino, Democratic city (Reading) inside a conservative rural county.
""", icon="⚠️")

st.markdown("""
### Limitations
- **Small, imbalanced data.** 67 counties and 5 elections; only 64 of 335 county-years are Democratic wins.
  The five elections of a county are strongly correlated, so the effective sample is closer to 67 than 335.
- **No political history.** Leaving out past votes is a design choice (it makes the question about
  demographics), but it means the model cannot see realignments such as 2016, when several counties moved
  right much faster than their demographics changed. Those counties show up as outliers.
- **Survey error.** ACS 5-year estimates for small counties (Cameron, Forest, Sullivan) have wide margins of
  error. Forest County's Black population is mostly a state prison.
- **One state.** The patterns are learned from Pennsylvania only and may not hold elsewhere.

### Ethics
County-level predictions should not be used to stereotype the people who live in a county or to target
voters. The app is meant for understanding broad patterns, and every prediction comes with the uncertainty
and outlier context shown on the County Profile page.
""")
