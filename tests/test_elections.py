"""Checks on data/processed/pa_elections.csv (step 1.1)."""

import pandas as pd
import pytest

from src.config import ELECTION_YEARS, N_COUNTIES
from src.data.download_elections import OUT_FILE

# Certified PA statewide presidential totals (PA Department of State).
# MIT's county sums match these exactly for 2012-2024. 2008 is ~0.3% short
# (certified: Obama 3,276,363 / McCain 2,655,885), so it gets a tolerance.
OFFICIAL_STATEWIDE = {
    2008: (3_276_363, 2_655_885),
    2012: (2_990_274, 2_680_434),
    2016: (2_926_441, 2_970_733),
    2020: (3_458_229, 3_377_674),
    2024: (3_423_042, 3_543_308),
}


@pytest.fixture(scope="module")
def elections() -> pd.DataFrame:
    if not OUT_FILE.exists():
        pytest.skip("run `python -m src.data.download_elections` first")
    return pd.read_csv(OUT_FILE, dtype={"fips": str})


def test_shape(elections):
    assert len(elections) == N_COUNTIES * len(ELECTION_YEARS)
    assert not elections.duplicated(["fips", "year"]).any()
    assert (elections.groupby("year")["fips"].nunique() == N_COUNTIES).all()


def test_targets_consistent(elections):
    assert elections["margin"].between(-100, 100).all()
    assert (elections["winner"] == elections["margin"].gt(0).map({True: "R", False: "D"})).all()
    assert (elections["abs_margin"] - elections["margin"].abs()).abs().max() < 1e-3


@pytest.mark.parametrize("year", ELECTION_YEARS)
def test_statewide_totals_match_official(elections, year):
    dem, rep = elections[elections["year"] == year][["dem_votes", "rep_votes"]].sum()
    official_dem, official_rep = OFFICIAL_STATEWIDE[year]
    tol = 0.005 if year == 2008 else 0
    assert abs(dem - official_dem) <= tol * official_dem
    assert abs(rep - official_rep) <= tol * official_rep
