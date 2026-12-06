"""Checks on the BLS unemployment (step 1.3) and geography (step 1.4) outputs."""

import pandas as pd
import pytest

from src.config import ELECTION_YEARS, N_COUNTIES
from src.data import download_bls, download_geo
from src.data.download_elections import OUT_FILE as ELECTIONS_FILE


def _load(path):
    if not path.exists():
        pytest.skip(f"{path.name} missing; run the download script first")
    return pd.read_csv(path, dtype={"fips": str})


@pytest.fixture(scope="module")
def unemployment():
    return _load(download_bls.OUT_FILE)


@pytest.fixture(scope="module")
def geo():
    return _load(download_geo.OUT_FILE)


@pytest.mark.parametrize("name", ["unemployment", "geo"])
def test_shape_and_keys_match_elections(name, request):
    df = request.getfixturevalue(name)
    assert len(df) == N_COUNTIES * len(ELECTION_YEARS)
    assert not df.duplicated(["fips", "year"]).any()
    assert not df.isna().any().any()
    elections = _load(ELECTIONS_FILE)
    assert set(zip(df["fips"], df["year"])) == set(zip(elections["fips"], elections["year"]))


def test_unemployment_values(unemployment):
    assert unemployment["unemployment_rate"].between(1, 25).all()
    assert (unemployment["unemployed"] < unemployment["labor_force"]).all()
    recomputed = unemployment["unemployed"] / unemployment["labor_force"] * 100
    assert (recomputed - unemployment["unemployment_rate"]).abs().max() < 0.05
    # Known shape of the business cycle: 2020 (COVID) above 2024 in every county.
    wide = unemployment.pivot(index="fips", columns="year", values="unemployment_rate")
    assert (wide[2020] > wide[2024]).all()


def test_geo_values(geo):
    assert geo["rucc"].between(1, 9).all()
    assert (geo["land_area_sqmi"] > 0).all()
    # Land area is a single vintage, so it must be identical across years.
    assert (geo.groupby("fips")["land_area_sqmi"].nunique() == 1).all()
    phila = geo[geo["fips"] == "42101"]
    assert (phila["rucc"] == 1).all()
    assert phila["land_area_sqmi"].iloc[0] == pytest.approx(134.3, abs=0.5)
