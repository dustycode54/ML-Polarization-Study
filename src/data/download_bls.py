"""Step 1.3: download annual county unemployment rates from BLS LAUS.

Source: U.S. Bureau of Labor Statistics, Local Area Unemployment Statistics
(LAUS), via the BLS Public Data API (https://api.bls.gov/publicAPI/).

Series IDs: ``LAUCN<5-digit fips>000000000<m>`` where m = 4 (unemployed) and
6 (labor force); not seasonally adjusted, monthly.

The keyless v1 API returns monthly values only (official annual averages need a
registered v2 key). Following the BLS method, the annual unemployment rate is
computed from the annual-average *levels*: mean(unemployed) / mean(labor force).
Results can differ from the published annual figures by rounding (~0.1 pt).

The v1 API allows 25 series and 10 years per request and 25 requests per day;
this script uses 12. Set ``BLS_API_KEY`` in .env to use the v2 API (higher limits).

Raw output: ``data/raw/bls_laus_pa_monthly.csv`` (monthly values, needed years only).
Processed output: ``data/processed/pa_unemployment.csv``:
    fips, year, labor_force, unemployed, unemployment_rate

Usage:
    python -m src.data.download_bls           # uses cached raw file
    python -m src.data.download_bls --force   # re-download
"""

import argparse
import os

import pandas as pd
import requests
from dotenv import load_dotenv

from src.config import DATA_PROCESSED, DATA_RAW, ELECTION_YEARS, N_COUNTIES, STATE_FIPS
from src.data.download_elections import OUT_FILE as ELECTIONS_FILE
from src.data.sources import TIMEOUT, log_source

API_V1 = "https://api.bls.gov/publicAPI/v1/timeseries/data/"
API_V2 = "https://api.bls.gov/publicAPI/v2/timeseries/data/"
RAW_FILE = DATA_RAW / "bls_laus_pa_monthly.csv"
PARTIAL_FILE = DATA_RAW / "bls_laus_pa_monthly.partial.csv"
OUT_FILE = DATA_PROCESSED / "pa_unemployment.csv"

MEASURES = {"04": "unemployed", "06": "labor_force"}
SERIES_PER_REQUEST = 25
YEARS_PER_REQUEST = 10


def _county_fips() -> list[str]:
    """PA county FIPS codes, taken from the step 1.1 election file."""
    if not ELECTIONS_FILE.exists():
        raise SystemExit("Run `python -m src.data.download_elections` first (provides the county list)")
    fips = sorted(pd.read_csv(ELECTIONS_FILE, dtype={"fips": str})["fips"].unique())
    assert len(fips) == N_COUNTIES and all(f.startswith(STATE_FIPS) for f in fips)
    return fips


def _year_windows() -> list[tuple[int, int]]:
    """Group the election years into spans the API accepts (<= 10 years each)."""
    windows, start = [], None
    for year in sorted(ELECTION_YEARS):
        if start is None:
            start = year
        elif year - start + 1 > YEARS_PER_REQUEST:
            windows.append((start, prev))
            start = year
        prev = year
    windows.append((start, prev))
    return windows


def fetch_raw(force: bool = False) -> None:
    if RAW_FILE.exists() and not force:
        print(f"Using cached {RAW_FILE.name} (pass --force to re-download)")
        return

    load_dotenv()
    key = os.getenv("BLS_API_KEY")
    url = API_V2 if key else API_V1

    # e.g. LAUCN421010000000004 = Philadelphia (42101), unemployed (04)
    series = [f"LAUCN{f}00000000{m}" for f in _county_fips() for m in MEASURES]
    assert all(len(s) == 20 for s in series)

    # Keyless use is capped at 25 requests/day, so progress is saved after every
    # request and a re-run resumes from the partial file instead of starting over.
    RAW_FILE.parent.mkdir(parents=True, exist_ok=True)
    cols = ["series_id", "year", "period", "value"]
    partial = pd.read_csv(PARTIAL_FILE, dtype=str) if PARTIAL_FILE.exists() and not force else pd.DataFrame(columns=cols)
    done = set(zip(partial["series_id"], partial["year"].astype(int)))

    for start, end in _year_windows():
        todo = [s for s in series if (s, end) not in done]
        for i in range(0, len(todo), SERIES_PER_REQUEST):
            payload = {"seriesid": todo[i:i + SERIES_PER_REQUEST],
                       "startyear": str(start), "endyear": str(end)}
            if key:
                payload["registrationkey"] = key
            resp = requests.post(url, json=payload, timeout=TIMEOUT)
            resp.raise_for_status()
            body = resp.json()
            if body.get("status") != "REQUEST_SUCCEEDED":
                raise SystemExit(
                    f"BLS API error: {body.get('message')}\n"
                    f"Progress saved to {PARTIAL_FILE.name}; re-run later (or set BLS_API_KEY) to resume."
                )
            batch = pd.DataFrame(
                [{"series_id": s["seriesID"], "year": obs["year"], "period": obs["period"], "value": obs["value"]}
                 for s in body["Results"]["series"] for obs in s["data"]],
                columns=cols,
            )
            if batch.empty:
                raise SystemExit(f"BLS API returned no data for {payload['seriesid'][:2]}...: {body.get('message')}")
            partial = pd.concat([partial, batch], ignore_index=True)
            partial.to_csv(PARTIAL_FILE, index=False)

    raw = partial.astype({"year": int})
    raw = raw[raw["year"].isin(ELECTION_YEARS)].sort_values(["series_id", "year", "period"])
    raw.to_csv(RAW_FILE, index=False)
    PARTIAL_FILE.unlink()
    log_source(
        RAW_FILE,
        "U.S. Bureau of Labor Statistics, Local Area Unemployment Statistics (LAUS)",
        "https://www.bls.gov/lau/",
        "BLS Public Data API; series LAUCN<fips>00000000{04,06}, monthly, not seasonally adjusted",
    )
    print(f"Downloaded {RAW_FILE} ({len(raw)} monthly observations)")


def process() -> pd.DataFrame:
    raw = pd.read_csv(RAW_FILE, dtype={"series_id": str, "value": str})
    raw = raw[raw["period"].str.fullmatch(r"M(0[1-9]|1[0-2])")]  # monthly rows only
    raw["fips"] = raw["series_id"].str[5:10]
    raw["measure"] = raw["series_id"].str[-2:].map(MEASURES)
    raw["value"] = pd.to_numeric(raw["value"], errors="raise")

    months = raw.groupby(["fips", "year", "measure"])["value"].count()
    assert (months == 12).all(), f"incomplete years:\n{months[months != 12]}"

    out = (
        raw.groupby(["fips", "year", "measure"])["value"].mean()
        .unstack("measure").reset_index()
    )
    out.columns.name = None
    out["unemployment_rate"] = (out["unemployed"] / out["labor_force"] * 100).round(2)
    out[["labor_force", "unemployed"]] = out[["labor_force", "unemployed"]].round().astype(int)
    out = out[["fips", "year", "labor_force", "unemployed", "unemployment_rate"]]
    out = out.sort_values(["year", "fips"]).reset_index(drop=True)

    assert len(out) == N_COUNTIES * len(ELECTION_YEARS), len(out)
    assert out["unemployment_rate"].between(1, 25).all()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="re-download the raw file")
    args = parser.parse_args()

    fetch_raw(force=args.force)
    out = process()
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_FILE, index=False)
    print(f"Wrote {OUT_FILE} ({len(out)} rows)")
    print(out.groupby("year")["unemployment_rate"].describe()[["min", "50%", "max"]].to_string())


if __name__ == "__main__":
    main()
