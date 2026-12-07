"""Shared writer for ``outputs/county_results.csv`` (hand-off contract, B -> C).

Several phases fill different columns of the same file: Phase 4 writes the
cluster and PC columns, Phase 5 the predictions, Phase 9 the outlier flags.
``update_county_results`` merges one phase's columns into the file on
(``fips``, ``year``) and leaves every other column as it was, so phases can
run in any order. Columns that no phase has written yet are empty.
"""

import pandas as pd

from src.config import ELECTION_YEARS, N_COUNTIES, OUTPUTS_DIR

RESULTS_FILE = OUTPUTS_DIR / "county_results.csv"
KEYS = ["fips", "year"]
RESULT_COLUMNS = [
    "fips", "county", "year", "actual_winner", "pred_winner", "p_rep",
    "cluster", "cluster_name", "pc1", "pc2", "is_outlier", "outlier_reason",
]


def read_county_results() -> pd.DataFrame:
    """The current results file, or an empty frame with the contract columns."""
    if RESULTS_FILE.exists():
        return pd.read_csv(RESULTS_FILE, dtype={"fips": str})
    return pd.DataFrame(columns=RESULT_COLUMNS)


def update_county_results(new: pd.DataFrame) -> pd.DataFrame:
    """Write ``new``'s columns into ``county_results.csv`` and return the file.

    ``new`` must have one row per (fips, year) for all 335 county-years and
    only contract columns. Columns in ``new`` replace the existing ones;
    the rest are kept.
    """
    unknown = set(new.columns) - set(RESULT_COLUMNS)
    if unknown:
        raise ValueError(f"not in the county_results contract: {sorted(unknown)}")
    if new.duplicated(KEYS).any() or len(new) != N_COUNTIES * len(ELECTION_YEARS):
        raise ValueError("expected one row per (fips, year) for every county-year")

    old = read_county_results()
    keep = [c for c in old.columns if c not in new.columns or c in KEYS]
    if old.empty:
        merged = new.copy()
    else:
        merged = old[keep].merge(new, on=KEYS, how="outer", validate="one_to_one")
    for col in RESULT_COLUMNS:
        if col not in merged:
            merged[col] = pd.NA
    merged = merged[RESULT_COLUMNS].sort_values(["year", "fips"]).reset_index(drop=True)

    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(RESULTS_FILE, index=False)
    return merged
