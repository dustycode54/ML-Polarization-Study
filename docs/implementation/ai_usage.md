# AI Usage Log

Running log for report section 9 (AI Usage, 5%). Add an entry whenever an AI tool helps with the project, so the final section can be compiled from real records instead of memory.

| Date | Member | Tool | Task | Extent of involvement | What was kept / changed |
|---|---|---|---|---|---|
| 2026-12-05 | | Claude Code | Drafted `docs/overview.md` and `docs/implementation/implementation_plan.md` from the course requirements and lecture notes | Generated the first drafts; the team chose the topic, research question, methods, roles and scope | |
| 2026-12-06 | | Claude Code | Phase 0 setup: folder structure, `.gitignore`, `.env.example`, pinned `requirements.txt`, README | Generated the scaffolding and README draft; versions were tested with a fresh Python 3.13 install | |
| 2026-12-06 | | Claude Code | Phase 1 data collection: download scripts for MIT elections, Census ACS, BLS LAUS, Census Gazetteer and USDA RUCC, plus data tests | Wrote the scripts and tests; election totals were checked against certified PA results; source choices (B15002 for education, CPI adjustment to 2024 dollars, computed BLS annual averages) still need team review | |
| 2026-12-06 | | Claude Code | Phase 2: merge script, feature engineering, dataset validation tests, generated data dictionary, EDA notebook, proposed feature freeze | Wrote the code, tests, notebook and freeze proposal; the 2008 `pop_change_pct` imputation and the three suggested redundant-feature drops need team review, and B must sign off on the feature list | |
| 2026-12-06 | | Claude Code | Phase 3: shared preprocessing pipeline and grouped CV (`src/features/preprocess.py`), feature-selection methods (`src/features/selection.py`), `notebooks/02_feature_selection.ipynb`, tests | Wrote the code, notebook and tests; found and worked around an sklearn scorer-cache bug that inverted ROC-AUC when a `pos_label=0` scorer was used; proposed the 15-feature final set and the D-side PR-AUC as the headline score, both of which need B's review | |
