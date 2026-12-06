"""Step 1.4: county land area and USDA Rural-Urban Continuum Codes.

Sources:
  * U.S. Census Bureau, 2024 Gazetteer Files (counties): land area in sq. miles.
    PA county boundaries did not change 2008-2024, so one vintage is used for
    every year (needed for population density in Phase 2.3).
  * USDA Economic Research Service, Rural-Urban Continuum Codes (RUCC),
    1 (metro, 1M+) to 9 (completely rural, not adjacent to a metro area).
    The 2013 edition (based on the 2010 Census) is used for 2008-2016 and the
    2023 edition (2020 Census) for 2020-2024.

Raw output:
    data/raw/census_gazetteer_2024_counties.txt
    data/raw/usda_rucc_2013.xls
    data/raw/usda_rucc_2023.csv
Processed output: ``data/processed/pa_geo.csv``:
    fips, year, land_area_sqmi, rucc, rucc_edition

Usage:
    python -m src.data.download_geo           # uses cached raw files
    python -m src.data.download_geo --force   # re-download
"""

import argparse
import io
import zipfile

import pandas as pd
import requests

from src.config import DATA_PROCESSED, DATA_RAW, ELECTION_YEARS, N_COUNTIES, STATE_FIPS, STATE_PO
from src.data.sources import TIMEOUT, download, log_source

GAZETTEER_URL = (
    "https://www2.census.gov/geo/docs/maps-data/data/gazetteer/"
    "2024_Gazetteer/2024_Gaz_counties_national.zip"
)
RUCC_PAGE = "https://www.ers.usda.gov/data-products/rural-urban-continuum-codes"
RUCC_URLS = {
    2013: "https://www.ers.usda.gov/media/5769/2013-rural-urban-continuum-codes.xls",
    2023: "https://www.ers.usda.gov/media/5768/2023-rural-urban-continuum-codes.csv",
}
# Which RUCC edition applies to each election year.
RUCC_EDITION_FOR_ELECTION = {2008: 2013, 2012: 2013, 2016: 2013, 2020: 2023, 2024: 2023}

GAZETTEER_FILE = DATA_RAW / "census_gazetteer_2024_counties.txt"
RUCC_FILES = {2013: DATA_RAW / "usda_rucc_2013.xls", 2023: DATA_RAW / "usda_rucc_2023.csv"}
OUT_FILE = DATA_PROCESSED / "pa_geo.csv"


def fetch_raw(force: bool = False) -> None:
    if force or not GAZETTEER_FILE.exists():
        resp = requests.get(GAZETTEER_URL, timeout=TIMEOUT)
        resp.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            (name,) = zf.namelist()
            GAZETTEER_FILE.parent.mkdir(parents=True, exist_ok=True)
            GAZETTEER_FILE.write_bytes(zf.read(name))
        log_source(GAZETTEER_FILE, "U.S. Census Bureau, 2024 Gazetteer Files (counties)",
                   GAZETTEER_URL, "national file; land area ALAND_SQMI")
        print(f"Downloaded {GAZETTEER_FILE.name}")

    for edition, url in RUCC_URLS.items():
        path = RUCC_FILES[edition]
        if force or not path.exists():
            download(url, path)
            log_source(path, f"USDA ERS, Rural-Urban Continuum Codes {edition}", RUCC_PAGE,
                       f"{edition} edition")
            print(f"Downloaded {path.name}")


def load_land_area() -> pd.DataFrame:
    gaz = pd.read_csv(GAZETTEER_FILE, sep="\t", dtype={"GEOID": str})
    gaz.columns = gaz.columns.str.strip()  # last header has trailing whitespace
    gaz = gaz[gaz["GEOID"].str.startswith(STATE_FIPS)]
    return gaz.rename(columns={"GEOID": "fips", "ALAND_SQMI": "land_area_sqmi"})[["fips", "land_area_sqmi"]]


def load_rucc(edition: int) -> pd.DataFrame:
    path = RUCC_FILES[edition]
    if edition == 2013:
        df = pd.read_excel(path, engine="calamine", dtype={"FIPS": str})
    else:
        # 2023 file is long format: one row per (county, attribute).
        long = pd.read_csv(path, dtype={"FIPS": str}, encoding="latin-1")
        df = long[long["Attribute"] == f"RUCC_{edition}"].rename(columns={"Value": f"RUCC_{edition}"})
    df = df[df["State"] == STATE_PO]
    out = pd.DataFrame({"fips": df["FIPS"].str.zfill(5), "rucc": pd.to_numeric(df[f"RUCC_{edition}"]).astype(int)})
    return out


def process() -> pd.DataFrame:
    land = load_land_area()
    rucc = {edition: load_rucc(edition) for edition in RUCC_FILES}

    frames = []
    for year in ELECTION_YEARS:
        edition = RUCC_EDITION_FOR_ELECTION[year]
        df = land.merge(rucc[edition], on="fips", how="outer", validate="one_to_one")
        df.insert(1, "year", year)
        df["rucc_edition"] = edition
        frames.append(df)

    out = pd.concat(frames, ignore_index=True).sort_values(["year", "fips"]).reset_index(drop=True)
    assert len(out) == N_COUNTIES * len(ELECTION_YEARS), len(out)
    assert not out.isna().any().any(), out[out.isna().any(axis=1)]
    assert out["rucc"].between(1, 9).all()
    assert (out["land_area_sqmi"] > 0).all()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="re-download raw files")
    args = parser.parse_args()

    fetch_raw(force=args.force)
    out = process()
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_FILE, index=False)
    print(f"Wrote {OUT_FILE} ({len(out)} rows)")
    print(out.pivot_table(index="rucc", columns="year", values="fips", aggfunc="count").fillna(0).astype(int).to_string())


if __name__ == "__main__":
    main()
