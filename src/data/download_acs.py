"""Step 1.2: download ACS 5-year demographic and economic estimates for PA counties.

Source: U.S. Census Bureau, American Community Survey 5-year estimates,
Census Data API (https://api.census.gov/data/<year>/acs/acs5).

Each election is matched to the 5-year release ending in that year
(``ACS_YEAR_FOR_ELECTION`` in ``src/config.py``); 2008 uses the 2009 release.

Variable codes are *not* stable across releases (e.g. B21001 gained summary
rows after 2009, shifting every code), so measures are defined by matching
variable **labels**, not codes. Educational attainment uses B15002 in every
year because B15003 does not exist before the 2012 release.

Raw output (per ACS release):
    data/raw/acs5/acs5_<year>.csv            estimates for all PA counties
    data/raw/acs5/acs5_<year>_variables.csv  variable code -> label

Processed output: ``data/processed/pa_acs.csv`` with one row per county per
election year. It holds counts and medians only; converting counts to
percentages is feature engineering (Phase 2.3).

Usage:
    python -m src.data.download_acs           # uses cached raw files
    python -m src.data.download_acs --force   # re-download
"""

import argparse
import os
import re

import pandas as pd
import requests
from dotenv import load_dotenv

from src.config import (
    ACS_YEAR_FOR_ELECTION, CPI_BASE_YEAR, CPI_U_ANNUAL, DATA_PROCESSED, DATA_RAW,
    N_COUNTIES, STATE_FIPS,
)
from src.data.sources import TIMEOUT, log_source

API = "https://api.census.gov/data/{year}/acs/acs5"
RAW_DIR = DATA_RAW / "acs5"
OUT_FILE = DATA_PROCESSED / "pa_acs.csv"
MAX_VARS_PER_REQUEST = 49  # API limit is 50 per call

GROUPS = [
    "B01003",  # total population
    "B01002",  # median age
    "B15002",  # educational attainment, population 25+
    "B03002",  # Hispanic origin by race
    "B19013",  # median household income
    "B17001",  # poverty status
    "B25003",  # housing tenure
    "B25077",  # median home value
    "B05002",  # place of birth / nativity
    "B21001",  # veteran status, civilian population 18+
    "C24030",  # industry, civilian employed population 16+
]

# Output column -> (table, regex matched against the normalized label).
# Normalized label: "Estimate!!" prefix and ":" removed, lowercased,
# e.g. "total!!male!!bachelor's degree". All matching variables are summed.
MEASURES = {
    "population":         ("B01003", r"total"),
    "median_age":         ("B01002", r"median age( --)?!!total"),
    "pop_25plus":         ("B15002", r"total"),
    "bachelors_plus":     ("B15002", r"total!!(male|female)!!(bachelor's|master's|professional school|doctorate) degree"),
    "race_universe":      ("B03002", r"total"),
    "white_nh":           ("B03002", r"total!!not hispanic or latino!!white alone"),
    "black_nh":           ("B03002", r"total!!not hispanic or latino!!black or african american alone"),
    "hispanic":           ("B03002", r"total!!hispanic or latino"),
    "median_hh_income":   ("B19013", r"median household income in the past 12 months .*"),
    "poverty_universe":   ("B17001", r"total"),
    "below_poverty":      ("B17001", r"total!!income in the past 12 months below poverty level"),
    "occupied_units":     ("B25003", r"total"),
    "owner_occupied":     ("B25003", r"total!!owner occupied"),
    "median_home_value":  ("B25077", r"median value \(dollars\)"),
    "nativity_universe":  ("B05002", r"total"),
    "foreign_born":       ("B05002", r"total!!foreign[ -]born"),
    "civ_pop_18plus":     ("B21001", r"total"),
    # Age-specific leaf rows exist in every release; the summary rows don't.
    "veterans":           ("B21001", r"total!!(male|female)!!\d[^!]*!!veteran"),
    "employed_16plus":    ("C24030", r"total"),
    "emp_manufacturing":  ("C24030", r"total!!(male|female)!!manufacturing"),
    "emp_ag_mining":      ("C24030", r"total!!(male|female)!!agriculture, forestry, fishing and hunting, and mining"),
}
DOLLAR_MEASURES = ["median_hh_income", "median_home_value"]


def _api_key() -> str:
    load_dotenv()
    key = os.getenv("CENSUS_API_KEY")
    if not key:
        raise SystemExit("Set CENSUS_API_KEY in .env (see .env.example)")
    return key


def _raw_paths(year: int):
    return RAW_DIR / f"acs5_{year}.csv", RAW_DIR / f"acs5_{year}_variables.csv"


def fetch_year(year: int, key: str) -> None:
    """Download every group's estimates (and labels) for one ACS release."""
    url = API.format(year=year)
    data, labels = None, []
    for group in GROUPS:
        meta = requests.get(f"{url}/groups/{group}.json", timeout=TIMEOUT)
        meta.raise_for_status()
        variables = {
            code: v["label"] for code, v in meta.json()["variables"].items()
            if re.fullmatch(rf"{group}_\d{{3}}E", code)
        }
        labels += [(code, group, label) for code, label in variables.items()]

        codes = sorted(variables)
        for i in range(0, len(codes), MAX_VARS_PER_REQUEST):
            resp = requests.get(
                url,
                params={"get": ",".join(codes[i:i + MAX_VARS_PER_REQUEST]),
                        "for": "county:*", "in": f"state:{STATE_FIPS}", "key": key},
                timeout=TIMEOUT,
            )
            if not resp.ok:
                raise SystemExit(f"Census API error {resp.status_code} for {group} {year}: {resp.text[:300]}")
            rows = resp.json()
            df = pd.DataFrame(rows[1:], columns=rows[0])
            df["fips"] = df.pop("state") + df.pop("county")
            df = df.set_index("fips")
            data = df if data is None else data.join(df)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    data_path, var_path = _raw_paths(year)
    data.sort_index().to_csv(data_path)
    pd.DataFrame(labels, columns=["code", "group", "label"]).sort_values("code").to_csv(var_path, index=False)
    for path in (data_path, var_path):
        log_source(
            path,
            f"U.S. Census Bureau, ACS 5-year {year - 4}-{year}",
            API.format(year=year),
            f"PA counties; tables {', '.join(GROUPS)}",
        )
    print(f"Downloaded ACS 5-year {year}")


def _normalize(label: str) -> str:
    return label.removeprefix("Estimate!!").replace(":", "").lower()


def build_measures(year: int) -> pd.DataFrame:
    """Compute the MEASURES columns for one release from its raw files."""
    data_path, var_path = _raw_paths(year)
    data = pd.read_csv(data_path, dtype={"fips": str}).set_index("fips")
    labels = pd.read_csv(var_path)
    labels["norm"] = labels["label"].map(_normalize)

    out = pd.DataFrame(index=data.index)
    for name, (group, pattern) in MEASURES.items():
        codes = labels.loc[
            (labels["group"] == group) & labels["norm"].str.fullmatch(pattern), "code"
        ].tolist()
        if not codes:
            raise ValueError(f"{year}: no {group} variables match {name!r} ({pattern})")
        values = data[codes].apply(pd.to_numeric)
        # The API uses large negative sentinels (e.g. -666666666) for missing.
        if (values < 0).any().any():
            raise ValueError(f"{year}: missing-value sentinel in {name} ({codes})")
        out[name] = values.sum(axis=1)
    return out


def process() -> pd.DataFrame:
    frames = []
    for election_year, acs_year in ACS_YEAR_FOR_ELECTION.items():
        df = build_measures(acs_year)
        df.insert(0, "year", election_year)
        df.insert(1, "acs_year", acs_year)
        # ACS dollars are in the release's final-year dollars; convert to 2024 dollars.
        factor = CPI_U_ANNUAL[CPI_BASE_YEAR] / CPI_U_ANNUAL[acs_year]
        for col in DOLLAR_MEASURES:
            df[f"{col}_{CPI_BASE_YEAR}usd"] = (df[col] * factor).round()
        frames.append(df.reset_index())

    out = pd.concat(frames, ignore_index=True).sort_values(["year", "fips"]).reset_index(drop=True)
    _validate(out)
    return out


def _validate(out: pd.DataFrame) -> None:
    assert (out.groupby("year")["fips"].nunique() == N_COUNTIES).all()
    assert not out.duplicated(["fips", "year"]).any()
    assert not out.isna().any().any(), out.columns[out.isna().any()].tolist()
    pairs = [
        ("bachelors_plus", "pop_25plus"), ("white_nh", "race_universe"),
        ("black_nh", "race_universe"), ("hispanic", "race_universe"),
        ("below_poverty", "poverty_universe"), ("owner_occupied", "occupied_units"),
        ("foreign_born", "nativity_universe"), ("veterans", "civ_pop_18plus"),
        ("emp_manufacturing", "employed_16plus"), ("emp_ag_mining", "employed_16plus"),
    ]
    for part, whole in pairs:
        assert (out[part] <= out[whole]).all(), f"{part} exceeds {whole}"
        assert (out[part] >= 0).all()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="re-download raw files")
    args = parser.parse_args()

    key = None
    for acs_year in sorted(set(ACS_YEAR_FOR_ELECTION.values())):
        if _raw_paths(acs_year)[0].exists() and not args.force:
            print(f"Using cached ACS 5-year {acs_year} (pass --force to re-download)")
            continue
        key = key or _api_key()
        fetch_year(acs_year, key)

    out = process()
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_FILE, index=False)
    print(f"Wrote {OUT_FILE} ({len(out)} rows, {out.shape[1]} columns)")


if __name__ == "__main__":
    main()
