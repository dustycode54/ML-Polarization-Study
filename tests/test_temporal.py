import joblib
import pandas as pd
import pytest

from src.analysis import temporal as tm
from src.config import ELECTION_YEARS, N_COUNTIES
from src.data.build_dataset import OUT_FILE
from src.features.preprocess import load_modeling_data


@pytest.fixture(scope="module")
def df():
    if not OUT_FILE.exists():
        pytest.skip("run `python -m src.data.build_dataset` first")
    return load_modeling_data()[3]


def test_county_temporal_shapes_and_math(df):
    out = tm.compute_county_temporal(df)
    assert len(out) == N_COUNTIES * len(ELECTION_YEARS)
    assert not out.duplicated(["fips", "year"]).any()
    first = out[out["year"] == 2008]
    assert first["margin_shift"].isna().all()
    for row in out.itertuples():
        if row.year != 2008:
            previous = df[(df["fips"] == row.fips) & (df["year"] == row.year - 4)]
            if len(previous):
                assert abs(row.margin_shift - (row.margin - previous.iloc[0]["margin"])) < 1e-6
    assert (out.groupby("fips")["total_shift"].nunique() == 1).all()
    assert out["flipped"].between(0, 1).all()


def test_polarization_trend(df):
    trend = tm.statewide_polarization(df)
    assert len(trend) == len(ELECTION_YEARS)
    assert set(trend["year"]) == set(ELECTION_YEARS)
    assert (trend["landslide_count"] >= 0).all()
    assert (trend["county_margin_std"] >= 0).all()
    assert (trend["mean_absolute_margin"] >= 0).all()


def test_cluster_migration_and_shift_outputs(df):
    pipeline = tm.PIPELINE_FILE
    if not pipeline.exists():
        pytest.skip("run `python -m src.models.train` and `python -m src.analysis.cluster` first")
    pipe = joblib.load(pipeline)
    migration = tm.cluster_migration(df, pipe)
    assert len(migration) == 335
    assert set(migration["cluster"]) == {0, 1, 2}
    table = tm.cluster_transition_table(migration)
    assert table.shape == (3, 3)
    assert int(table.to_numpy().sum()) == N_COUNTIES

    correlations, coefficients, predictions = tm.predict_shift(df)
    assert len(correlations) == len(tm.FEATURES)
    assert len(coefficients) == len(tm.FEATURES)
    assert len(predictions) == N_COUNTIES
    assert correlations["abs_pearson_r"].is_monotonic_decreasing
