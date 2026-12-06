"""Checks on the ACS pull (step 1.2)."""

import pandas as pd
import pytest

from src.config import ACS_YEAR_FOR_ELECTION, ELECTION_YEARS, N_COUNTIES
from src.data.download_acs import MEASURES, OUT_FILE, _normalize, _raw_paths

# How many ACS variables each label pattern should sum, in every release.
# Catches a pattern silently matching extra or missing rows after a label change.
EXPECTED_MATCHES = {"bachelors_plus": 8, "veterans": 10, "emp_manufacturing": 2, "emp_ag_mining": 2}


@pytest.fixture(scope="module")
def acs() -> pd.DataFrame:
    if not OUT_FILE.exists():
        pytest.skip("run `python -m src.data.download_acs` first")
    return pd.read_csv(OUT_FILE, dtype={"fips": str})


@pytest.mark.parametrize("acs_year", sorted(set(ACS_YEAR_FOR_ELECTION.values())))
def test_label_patterns_match_expected_counts(acs_year):
    labels = pd.read_csv(_raw_paths(acs_year)[1])
    labels["norm"] = labels["label"].map(_normalize)
    for name, (group, pattern) in MEASURES.items():
        n = ((labels["group"] == group) & labels["norm"].str.fullmatch(pattern)).sum()
        assert n == EXPECTED_MATCHES.get(name, 1), f"{acs_year} {name}: {n} matches"


def test_shape(acs):
    assert len(acs) == N_COUNTIES * len(ELECTION_YEARS)
    assert not acs.duplicated(["fips", "year"]).any()
    assert not acs.isna().any().any()
    assert (acs["acs_year"] == acs["year"].map(ACS_YEAR_FOR_ELECTION)).all()


def test_shares_plausible(acs):
    share = lambda part, whole: acs[part] / acs[whole] * 100  # noqa: E731
    assert share("bachelors_plus", "pop_25plus").between(5, 70).all()
    assert share("white_nh", "race_universe").between(25, 100).all()
    assert share("below_poverty", "poverty_universe").between(2, 35).all()
    assert share("owner_occupied", "occupied_units").between(40, 95).all()
    assert share("veterans", "civ_pop_18plus").between(2, 20).all()
    assert acs["median_age"].between(25, 60).all()


def test_philadelphia_2024_population(acs):
    phila = acs[(acs["fips"] == "42101") & (acs["year"] == 2024)]
    assert phila["population"].item() == 1_579_706
