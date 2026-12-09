"""Phase 10: every Streamlit page runs without errors, and the what-if
predictor responds to its inputs.

Uses Streamlit's headless ``AppTest`` runner, so no browser or server is
needed. Each page is run as a script from ``app/`` (the same way
``streamlit run app/streamlit_app.py`` loads it).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parent.parent / "app"
PAGES = ["streamlit_app.py", "home.py", *sorted(p.relative_to(APP).as_posix() for p in (APP / "pages").glob("*.py"))]

sys.path.insert(0, str(APP))  # so tests can import app/common.py


def run(page: str, **state) -> AppTest:
    at = AppTest.from_file(str(APP / page), default_timeout=60)
    for k, v in state.items():
        at.session_state[k] = v
    return at.run()


def test_all_pages_found():
    assert len(PAGES) == 8


@pytest.mark.parametrize("page", PAGES)
def test_page_runs_without_errors(page):
    at = run(page)
    assert not at.exception, at.exception
    assert at.title, f"{page} has no title"


@pytest.mark.parametrize("fips", ["42101", "42041", "42023"])  # Philadelphia, Cumberland, Cameron
def test_profile_and_whatif_for_other_counties(fips):
    for page in ("pages/1_County_Profile.py", "pages/2_What_If.py"):
        at = run(page, fips=fips)
        assert not at.exception, (page, fips, at.exception)


def test_map_layers_and_years():
    at = run("home.py")
    layer = at.selectbox[0]
    for option in layer.options:
        at = layer.set_value(option).run()
        assert not at.exception, (option, at.exception)
        layer = at.selectbox[0]
    at.segmented_control[0].set_value(2008).run()
    assert not at.exception


def test_whatif_slider_changes_prediction():
    at = run("pages/2_What_If.py", fips="42101")
    before = at.metric[0].value
    # The first slider is the feature with the largest coefficient; move it to an extreme.
    s = at.slider[0]
    s.set_value(s.max if float(before) < 0.5 else s.min).run()
    assert not at.exception
    assert at.metric[0].value != before


def test_live_shap_matches_saved_shap_values():
    """The what-if page's live explanation reproduces outputs/shap_values.csv."""
    from common import MODEL_FEATURES, explain, load_dataset, load_shap

    ds, shap = load_dataset(), load_shap()
    for fips, year in [("42101", 2024), ("42041", 2016), ("42005", 2008)]:
        row = ds[(ds["fips"] == fips) & (ds["year"] == year)][MODEL_FEATURES].astype(float)
        _, contrib, _ = explain(row)
        saved = shap[(shap["fips"] == fips) & (shap["year"] == year)][MODEL_FEATURES].iloc[0]
        np.testing.assert_allclose(contrib.values, saved.values, atol=1e-4)


def test_explain_adds_up_to_predict_proba():
    from common import MODEL_FEATURES, explain, load_dataset

    row = load_dataset()[MODEL_FEATURES].iloc[[10]].astype(float)
    p, contrib, base = explain(row)
    assert p == pytest.approx(1 / (1 + np.exp(-(base + contrib.sum()))), abs=1e-6)
    assert isinstance(contrib, pd.Series)
