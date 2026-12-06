"""Step 1.1: download and process PA county presidential election results.

Source: MIT Election Data + Science Lab, "County Presidential Election Returns
2000-2024", Harvard Dataverse, doi:10.7910/DVN/VOQCHQ (CC0).

Harvard Dataverse requires a guestbook entry (name, email, institution,
position) before the file can be downloaded. The script reads these from
``.env`` (``DATAVERSE_NAME``, ``DATAVERSE_EMAIL``, ``DATAVERSE_INSTITUTION``,
``DATAVERSE_POSITION``) and submits them through the Dataverse API, which
returns a short-lived signed download URL.

Output: ``data/processed/pa_elections.csv`` with one row per county per
election year:
    fips, county, year, dem_votes, rep_votes, total_votes,
    margin (two-party, R% - D%), winner (R/D), abs_margin

Usage:
    python -m src.data.download_elections           # uses cached raw file
    python -m src.data.download_elections --force   # re-download
"""

import argparse
import os

import pandas as pd
import requests
from dotenv import load_dotenv

from src.config import DATA_PROCESSED, DATA_RAW, ELECTION_YEARS, N_COUNTIES, STATE_PO
from src.data.sources import TIMEOUT, download, log_source

DATAVERSE = "https://dataverse.harvard.edu"
DOI = "doi:10.7910/DVN/VOQCHQ"
FILE_ID = 13573089  # countypres_2000-2024 (dataset version 20.0)
RAW_FILE = DATA_RAW / "mit_countypres_2000-2024.csv"
OUT_FILE = DATA_PROCESSED / "pa_elections.csv"

GUESTBOOK_VARS = {
    "name": "DATAVERSE_NAME",
    "email": "DATAVERSE_EMAIL",
    "institution": "DATAVERSE_INSTITUTION",
    "position": "DATAVERSE_POSITION",
}


def _guestbook_response() -> dict:
    load_dotenv()
    missing = [var for var in GUESTBOOK_VARS.values() if not os.getenv(var)]
    if missing:
        raise SystemExit(
            "Harvard Dataverse requires a guestbook entry to download this file.\n"
            f"Set these in .env (see .env.example): {', '.join(missing)}"
        )
    return {field: os.environ[var] for field, var in GUESTBOOK_VARS.items()}


def fetch_raw(force: bool = False) -> None:
    """Download the full national file (original CSV format) to data/raw/."""
    if RAW_FILE.exists() and not force:
        print(f"Using cached {RAW_FILE.name} (pass --force to re-download)")
        return

    resp = requests.post(
        f"{DATAVERSE}/api/access/datafile/{FILE_ID}",
        params={"signed": "true"},
        json={"guestbookResponse": _guestbook_response()},
        timeout=TIMEOUT,
    )
    resp.raise_for_status()
    body = resp.json()
    if body.get("status") != "OK":
        raise SystemExit(f"Dataverse refused the download: {body.get('message')}")

    signed_url = body["data"]["signedUrl"]
    download(signed_url, RAW_FILE, params={"format": "original"})
    log_source(
        RAW_FILE,
        "MIT Election Data + Science Lab, County Presidential Election Returns 2000-2024 (Harvard Dataverse, CC0)",
        f"https://doi.org/{DOI.removeprefix('doi:')}",
        f"Dataverse file id {FILE_ID}; national file, filtered to PA in processing",
    )
    print(f"Downloaded {RAW_FILE}")


def _pick_mode(group: pd.DataFrame) -> pd.DataFrame:
    """Use the TOTAL rows when a county-year has them; otherwise sum the vote modes."""
    if (group["mode"] == "TOTAL").any():
        return group[group["mode"] == "TOTAL"]
    return group


def process() -> pd.DataFrame:
    """Filter to PA and the target years and compute the vote-based targets."""
    df = pd.read_csv(RAW_FILE, dtype={"county_fips": str})
    df = df[(df["state_po"] == STATE_PO) & (df["year"].isin(ELECTION_YEARS))]
    df = df[df["office"].str.upper() == "US PRESIDENT"]

    # Some years report votes by mode (election day, mail, ...) instead of a
    # single TOTAL row. Keep TOTAL where it exists, else sum all modes.
    df = df.groupby(["year", "county_fips"], group_keys=False)[df.columns].apply(_pick_mode)

    df["fips"] = df["county_fips"].str.split(".").str[0].str.zfill(5)
    df["county"] = df["county_name"].str.title()

    party_votes = (
        df[df["party"].isin(["DEMOCRAT", "REPUBLICAN"])]
        .pivot_table(index=["fips", "county", "year"], columns="party",
                     values="candidatevotes", aggfunc="sum")
        .rename(columns={"DEMOCRAT": "dem_votes", "REPUBLICAN": "rep_votes"})
    )
    total_votes = df.groupby(["fips", "county", "year"])["candidatevotes"].sum().rename("total_votes")

    out = party_votes.join(total_votes).reset_index()
    out.columns.name = None
    out[["dem_votes", "rep_votes", "total_votes"]] = out[["dem_votes", "rep_votes", "total_votes"]].astype(int)

    two_party = out["rep_votes"] + out["dem_votes"]
    out["margin"] = (out["rep_votes"] - out["dem_votes"]) / two_party * 100
    out["winner"] = (out["margin"] > 0).map({True: "R", False: "D"})
    out["abs_margin"] = out["margin"].abs()

    out = out.sort_values(["year", "fips"]).reset_index(drop=True)
    _validate(out)
    return out


def _validate(out: pd.DataFrame) -> None:
    counts = out.groupby("year")["fips"].nunique()
    assert set(counts.index) == set(ELECTION_YEARS), f"missing years: {counts}"
    assert (counts == N_COUNTIES).all(), f"expected {N_COUNTIES} counties per year:\n{counts}"
    assert not out.duplicated(["fips", "year"]).any(), "duplicate fips-year rows"
    assert out["fips"].str.match(r"^42\d{3}$").all(), "non-PA FIPS codes"
    assert (out["total_votes"] >= out["dem_votes"] + out["rep_votes"]).all()
    assert out["margin"].between(-100, 100).all()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="re-download the raw file")
    args = parser.parse_args()

    fetch_raw(force=args.force)
    out = process()
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_FILE, index=False, float_format="%.4f")
    print(f"Wrote {OUT_FILE} ({len(out)} rows)")
    print(out.groupby("year")["winner"].value_counts().unstack().to_string())


if __name__ == "__main__":
    main()
