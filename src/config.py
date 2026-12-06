"""Shared project constants and paths.

Every script imports from here so years, paths and IDs live in one place.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
SOURCES_LOG = DATA_RAW / "SOURCES.md"

# Pennsylvania
STATE_FIPS = "42"
STATE_PO = "PA"
N_COUNTIES = 67

# Presidential election years studied
ELECTION_YEARS = [2008, 2012, 2016, 2020, 2024]

# ACS 5-year release matched to each election (release ending in that year).
# County-level ACS 5-year data starts with the 2009 release (2005-2009), so
# 2008 uses 2009.
ACS_YEAR_FOR_ELECTION = {2008: 2009, 2012: 2012, 2016: 2016, 2020: 2020, 2024: 2024}

# CPI-U, U.S. city average, all items, annual average (BLS series CUUR0000SA0).
# Used to convert ACS dollar amounts (reported in each release's final-year
# dollars) to constant 2024 dollars.
CPI_U_ANNUAL = {2009: 214.537, 2012: 229.594, 2016: 240.007, 2020: 258.811, 2024: 313.689}
CPI_BASE_YEAR = 2024

RANDOM_STATE = 42
