"""
pipeline/weather.py
===================
Hourly NOAA weather join + temporally-safe imputation.

Imputation strategy:
  ffill() propagates the last observed value forward — mirrors real-world
  sensor availability (you always know the *last* reading, never the next).
  bfill() handles leading NaNs at the very start of the series only (e.g.,
  weather data beginning at hour 1 while demand starts at hour 0).

  Critically: NO global mean/median imputation. That would leak the
  full-year distribution into every imputed row, including training rows
  whose future hasn't been observed yet.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

_WEATHER_DTYPES: dict[str, str] = {
    "temp_f":         "float32",
    "precip_in":      "float32",
    "wind_mph":       "float32",
    "visibility_mi":  "float32",
    "condition":      "category",
}

# Expected column name for the datetime field in the weather CSV.
# Override if your NOAA export uses a different header.
WEATHER_DATETIME_COL = "datetime"


def join_weather_features(
    demand_df: pd.DataFrame,
    weather_path: Path,
) -> pd.DataFrame:
    """
    Merge hourly NOAA weather onto the demand matrix via pickup_ts alignment.

    Algorithm:
      1. Read weather CSV → cast dtypes
      2. Set weather index to its datetime column
      3. Reindex weather to the unique pickup_ts values in demand_df
         (fills gaps not present in the weather file with NaN)
      4. ffill → bfill to impute NaNs without leakage
      5. Left-join back onto demand_df

    The reindex + ffill approach is O(n log n) (sorted merge) and avoids
    an asof-merge that would require separate handling of the bfill head case.

    Parameters
    ----------
    demand_df    : Output of build_demand_feature_matrix()
    weather_path : Path to weather_nyc_2019.csv with an hourly datetime column
    """
    weather = _load_weather(weather_path)
    weather = _align_to_demand_timestamps(weather, demand_df["pickup_ts"].unique())
    return demand_df.merge(weather, on="pickup_ts", how="left")


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _load_weather(weather_path: Path) -> pd.DataFrame:
    """Read and cast the weather CSV."""
    weather = pd.read_csv(
        weather_path,
        parse_dates=[WEATHER_DATETIME_COL],
        dtype={k: v for k, v in _WEATHER_DTYPES.items() if k != "condition"},
    ).rename(columns={WEATHER_DATETIME_COL: "pickup_ts"})

    # condition is string → category; do after read to avoid unknown-category errors
    if "condition" in weather.columns:
        weather["condition"] = weather["condition"].astype("category")

    # Drop exact duplicate timestamps (NOAA sometimes has observation overlaps)
    weather = weather.drop_duplicates(subset=["pickup_ts"])

    logger.info("Weather loaded: %d hourly records", len(weather))
    return weather


def _align_to_demand_timestamps(
    weather: pd.DataFrame,
    demand_timestamps: pd.Series,
) -> pd.DataFrame:
    """
    Reindex weather to the exact set of timestamps present in the demand matrix.

    Any demand timestamp without a matching weather record becomes NaN.
    We then forward-fill (then back-fill for leading gaps) — preserving
    causal ordering so no future weather leaks into a given training row.
    """
    weather = weather.set_index("pickup_ts")

    # reindex to the union of demand timestamps; gaps → NaN rows
    weather = weather.reindex(pd.DatetimeIndex(demand_timestamps).sort_values())

    missing_before = weather.isna().any(axis=1).sum()
    if missing_before:
        logger.warning(
            "%d weather timestamps had no data; imputing via ffill/bfill",
            missing_before,
        )

    # ffill: propagate last known observation forward (temporally safe)
    # bfill: only fills leading NaNs at the start of the series
    weather = weather.ffill().bfill()

    return weather.reset_index().rename(columns={"index": "pickup_ts"})
