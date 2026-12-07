"""Phase 7: change over time from 2008 through 2024.

Margins are two-party R minus D percentages, so a positive margin shift means
the county moved towards the Republican candidate.
"""

import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.analysis.cluster import CLUSTER_NAMES, PIPELINE_FILE
from src.config import ELECTION_YEARS, MODELS_DIR, OUTPUTS_DIR
from src.features.build_features import FEATURES
from src.features.preprocess import load_modeling_data

TEMPORAL_DIR = OUTPUTS_DIR / "temporal"
MARGINS_FILE = TEMPORAL_DIR / "county_margins.csv"
POLARIZATION_FILE = TEMPORAL_DIR / "polarization_trend.csv"
MIGRATION_FILE = TEMPORAL_DIR / "cluster_migration.csv"
TRANSITIONS_FILE = TEMPORAL_DIR / "cluster_transitions.csv"
SHIFT_CORRELATIONS_FILE = TEMPORAL_DIR / "shift_correlations.csv"
SHIFT_RIDGE_FILE = TEMPORAL_DIR / "shift_ridge_coefficients.csv"
SHIFT_PREDICTIONS_FILE = TEMPORAL_DIR / "shift_predictions.csv"
POLARIZATION_FIGURE = TEMPORAL_DIR / "polarization_trend.png"
TRANSITION_FIGURE = TEMPORAL_DIR / "cluster_transition_heatmap.png"


def compute_county_temporal(df: pd.DataFrame) -> pd.DataFrame:
    """Per-county-year margins, consecutive shifts, flips and 2008-2024 shifts."""
    required = {"fips", "county", "year", "margin", "winner"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"missing temporal columns: {sorted(missing)}")

    out = df[list(required.intersection(df.columns))].copy()
    out = out.sort_values(["fips", "year"]).reset_index(drop=True)
    out["margin_shift"] = out.groupby("fips")["margin"].diff()
    out["flipped"] = (
        out.groupby("fips")["winner"].shift(1).notna()
        & (out.groupby("fips")["winner"].shift(1) != out["winner"])
    ).astype(int)
    out["flip_year"] = np.where(out["flipped"].eq(1), out["year"], np.nan)

    first = out[out["year"] == ELECTION_YEARS[0]][["fips", "margin"]].set_index("fips")
    last = out[out["year"] == ELECTION_YEARS[-1]][["fips", "margin"]].set_index("fips")
    total = last["margin"].sub(first["margin"]).rename("total_shift")
    out = out.merge(total, left_on="fips", right_index=True, validate="many_to_one")
    out["ever_flipped"] = out.groupby("fips")["flipped"].transform("max").astype(int)
    out["flip_years"] = out.groupby("fips")["flip_year"].transform(
        lambda s: ";".join(str(int(v)) for v in s.dropna().sort_values())
    )
    return out.sort_values(["year", "fips"]).reset_index(drop=True)


# Descriptive aliases for notebook and app use.
margin_history = compute_county_temporal
county_temporal = compute_county_temporal


def statewide_polarization(df: pd.DataFrame) -> pd.DataFrame:
    """Statewide margin dispersion and strength of each election."""
    required = {"year", "margin"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"missing statewide columns: {sorted(missing)}")

    return (
        df.groupby("year", sort=True)["margin"]
        .agg(
            county_margin_std="std",
            landslide_count=lambda s: int(s.abs().gt(20).sum()),
            mean_absolute_margin=lambda s: float(s.abs().mean()),
        )
        .reset_index()
    )


polarization_trend = statewide_polarization


def cluster_migration(df: pd.DataFrame, pipe=None) -> pd.DataFrame:
    """Apply the saved K-means pipeline and record cluster in each election."""
    if pipe is None:
        pipe = joblib.load(PIPELINE_FILE)
    labels = pipe.predict(df)
    out = df[["fips", "county", "year"]].copy()
    out["cluster"] = labels
    out["cluster_name"] = out["cluster"].map(CLUSTER_NAMES)
    return out.sort_values(["year", "fips"]).reset_index(drop=True)


def cluster_transition_table(migration: pd.DataFrame) -> pd.DataFrame:
    """Three-by-three transition table for 2008 to 2024."""
    start = migration[migration["year"] == ELECTION_YEARS[0]][["fips", "cluster"]].set_index("fips")["cluster"]
    end = migration[migration["year"] == ELECTION_YEARS[-1]][["fips", "cluster"]].set_index("fips")["cluster"]
    paired = pd.concat({"from_2008": start, "to_2024": end}, axis=1).dropna()
    table = pd.crosstab(paired["from_2008"], paired["to_2024"])
    table = table.reindex(index=range(3), columns=range(3), fill_value=0)
    table.index = [CLUSTER_NAMES[i] for i in table.index]
    table.columns = [CLUSTER_NAMES[i] for i in table.columns]
    table.index.name = "2008 cluster"
    table.columns.name = "2024 cluster"
    return table


cluster_migration_table = cluster_transition_table


def predict_shift(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Correlations and a standardized ridge model for 2008 -> 2024 margin shift."""
    baseline = df[df["year"] == ELECTION_YEARS[0]].set_index("fips")
    final = df[df["year"] == ELECTION_YEARS[-1]].set_index("fips")
    target = final["margin"].sub(baseline["margin"]).rename("margin_shift")
    baseline = baseline.loc[target.index]

    missing = [f for f in FEATURES if f not in baseline.columns]
    if missing:
        raise ValueError(f"missing baseline features: {missing}")

    rows = []
    X = baseline[FEATURES].astype(float)
    y = target.astype(float)
    for feature in FEATURES:
        x = X[feature]
        valid = x.notna() & y.notna()
        r, p = pearsonr(x.loc[valid], y.loc[valid])
        rows.append({
            "feature": feature,
            "pearson_r": r,
            "p_value": p,
            "abs_pearson_r": abs(r),
        })
    correlations = pd.DataFrame(rows).sort_values("abs_pearson_r", ascending=False).reset_index(drop=True)

    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    ridge.fit(X, y)
    coefs = ridge.named_steps["ridge"].coef_
    coefficients = pd.DataFrame({
        "feature": FEATURES,
        "standardized_ridge_coef": coefs,
        "abs_standardized_ridge_coef": np.abs(coefs),
    }).sort_values("abs_standardized_ridge_coef", ascending=False).reset_index(drop=True)

    predictions = pd.DataFrame({
        "fips": target.index,
        "county": baseline["county"].to_numpy(),
        "margin_shift_actual": y.to_numpy(),
        "margin_shift_ridge": ridge.predict(X),
    }).sort_values("fips").reset_index(drop=True)
    return correlations, coefficients, predictions


shift_predictors = predict_shift


def plot_polarization(trend: pd.DataFrame, path=POLARIZATION_FIGURE) -> None:
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(trend["year"], trend["county_margin_std"], marker="o", color="#1f77b4",
             label="std. dev. of county margins")
    ax1.plot(trend["year"], trend["mean_absolute_margin"], marker="o", color="#ff7f0e",
             label="mean absolute margin")
    ax1.set_xlabel("Election year")
    ax1.set_ylabel("Percentage points")
    ax1.set_xticks(trend["year"])
    ax1.grid(alpha=0.25)
    ax2 = ax1.twinx()
    ax2.bar(trend["year"], trend["landslide_count"], alpha=0.18, width=2.5, color="#2ca02c",
            label="landslide counties")
    ax2.set_ylabel("Count of |margin| > 20")
    lines = ax1.lines + ax2.collections
    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels, loc="upper left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_transition(table: pd.DataFrame, path=TRANSITION_FIGURE) -> None:
    fig, ax = plt.subplots(figsize=(9, 7))
    image = ax.imshow(table.to_numpy(), cmap="Blues")
    ax.set_xticks(range(len(table.columns)), table.columns, rotation=35, ha="right")
    ax.set_yticks(range(len(table.index)), table.index)
    ax.set_xlabel(table.columns.name)
    ax.set_ylabel(table.index.name)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            ax.text(j, i, str(table.iat[i, j]), ha="center", va="center",
                    color="white" if table.iat[i, j] > table.to_numpy().max() * 0.5 else "black")
    fig.colorbar(image, ax=ax, label="counties")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def build_temporal_outputs(df: pd.DataFrame = None) -> dict[str, pd.DataFrame]:
    """Build and save all Phase 7 CSV and figure outputs."""
    if df is None:
        df = load_modeling_data()[3]

    TEMPORAL_DIR.mkdir(parents=True, exist_ok=True)
    margins = compute_county_temporal(df)
    trend = statewide_polarization(df)

    pipeline = None
    if PIPELINE_FILE.exists():
        try:
            pipeline = joblib.load(PIPELINE_FILE)
        except (ModuleNotFoundError, ImportError):
            pipeline = None
    if pipeline is None:
        from src.analysis.cluster import fit_cluster_pipeline
        pipeline = fit_cluster_pipeline(df)
    migration = cluster_migration(df, pipeline)
    transitions = cluster_transition_table(migration)
    correlations, coefficients, predictions = predict_shift(df)

    margins.round(6).to_csv(MARGINS_FILE, index=False)
    trend.round(6).to_csv(POLARIZATION_FILE, index=False)
    migration.round(6).to_csv(MIGRATION_FILE, index=False)
    transitions.to_csv(TRANSITIONS_FILE)
    correlations.round(6).to_csv(SHIFT_CORRELATIONS_FILE, index=False)
    coefficients.round(6).to_csv(SHIFT_RIDGE_FILE, index=False)
    predictions.round(6).to_csv(SHIFT_PREDICTIONS_FILE, index=False)
    plot_polarization(trend)
    plot_transition(transitions)

    return {
        "county_margins": margins,
        "polarization_trend": trend,
        "cluster_migration": migration,
        "cluster_transitions": transitions,
        "shift_correlations": correlations,
        "shift_ridge_coefficients": coefficients,
        "shift_predictions": predictions,
    }


save_temporal_outputs = build_temporal_outputs


def main() -> None:
    outputs = build_temporal_outputs()
    print(f"Wrote {len(outputs['county_margins'])} county-year rows to {MARGINS_FILE}")
    print(f"Wrote {len(outputs['polarization_trend'])} statewide rows to {POLARIZATION_FILE}")
    print(f"Wrote {len(outputs['cluster_migration'])} cluster-migration rows to {MIGRATION_FILE}")
    print(f"Wrote shift analysis to {TEMPORAL_DIR}")
    print(f"\nFlips:\n{outputs['county_margins'][outputs['county_margins']['ever_flipped'] == 1][['county', 'flip_years']].drop_duplicates().to_string(index=False)}")


if __name__ == "__main__":
    main()
