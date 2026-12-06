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

RANDOM_STATE = 42
