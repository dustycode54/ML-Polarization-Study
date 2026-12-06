"""Step 2.2: validation of the merged modeling dataset ``pa_county_year.csv``."""

import pandas as pd
import pytest

from src.config import ELECTION_YEARS, N_COUNTIES
from src.data.build_dataset import COLUMNS, DICT_FILE, OUT_FILE, build
from src.features.build_features import FEATURES, LEAKY_COLUMNS, TARGET_COLUMNS


@pytest.fixture(scope="module")
def ds() -> pd.DataFrame:
    if not OUT_FILE.exists():
        pytest.skip("run `python -m src.data.build_dataset` first")
    return pd.read_csv(OUT_FILE, dtype={"fips": str})


def test_shape(ds):
    assert len(ds) == N_COUNTIES * len(ELECTION_YEARS) == 335
    assert sorted(ds["year"].unique()) == ELECTION_YEARS
    assert (ds.groupby("year")["fips"].nunique() == N_COUNTIES).all()


def test_keys(ds):
    assert not ds.duplicated(["fips", "year"]).any()
    assert ds["fips"].str.fullmatch(r"42\d{3}").all()
    # Each county keeps one name across years.
    assert (ds.groupby("fips")["county"].nunique() == 1).all()


def test_no_missing_features_or_targets(ds):
    cols = FEATURES + TARGET_COLUMNS
    assert not ds[cols].isna().any().any(), ds[cols].columns[ds[cols].isna().any()].tolist()
    # The only expected gap: no previous election for the first year.
    gaps = ds.loc[ds["temporal_prev_margin"].isna(), "year"]
    assert (gaps == ELECTION_YEARS[0]).all() and len(gaps) == N_COUNTIES


def test_ranges(ds):
    pct_cols = [c for c in ds.columns if c.startswith("pct_")] + ["unemployment_rate"]
    for col in pct_cols:
        assert ds[col].between(0, 100).all(), col
    assert ds["margin"].between(-100, 100).all()
    assert ds["abs_margin"].between(0, 100).all()
    assert ds["rucc"].between(1, 9).all()
    assert set(ds["winner"]) == {"R", "D"}


def test_targets_consistent(ds):
    assert ((ds["margin"] > 0) == (ds["winner"] == "R")).all()
    assert (ds["abs_margin"] - ds["margin"].abs()).abs().max() < 1e-3
    assert (ds["dem_votes"] + ds["rep_votes"] <= ds["total_votes"]).all()


def test_no_leakage_in_features():
    assert not set(FEATURES) & set(LEAKY_COLUMNS)
    assert not any("margin" in f or "votes" in f or f == "winner" for f in FEATURES)


def test_columns_documented(ds):
    assert list(ds.columns) == list(COLUMNS)
    assert set(FEATURES) <= set(ds.columns)
    text = DICT_FILE.read_text()
    for col in ds.columns:
        assert f"`{col}`" in text, col


def test_file_matches_build(ds):
    """The committed CSV is up to date with the build code."""
    pd.testing.assert_frame_equal(ds, build().reset_index(drop=True), check_dtype=False, atol=1e-4)


def test_spot_checks(ds):
    row = ds.set_index(["fips", "year"])
    phila = row.loc[("42101", 2024)]
    assert phila["county"] == "Philadelphia"
    assert phila["winner"] == "D" and phila["rucc"] == 1
    # Philadelphia: densest county; Cameron (42023): least dense.
    y2024 = ds[ds["year"] == 2024].set_index("fips")
    assert y2024["log_density"].idxmax() == "42101"
    assert y2024["log_density"].idxmin() == "42023"
