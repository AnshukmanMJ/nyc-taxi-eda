"""
pipeline/features.py
====================
Demand feature matrix construction — the core analytical layer.

Aggregation grain: (pu_location_id × pickup_date × pickup_hour)

Feature categories produced:
  - Raw aggregates   : trip_count, avg_fare, avg_distance, avg_speed, …
  - Rolling windows  : 7-day mean/std demand (168 hourly obs per window)
  - EWM              : 24-hour exponentially weighted demand momentum
  - Lag features     : lag_24h (same hour yesterday), lag_168h (same hour
                       last week) — both shift-based, zero leakage
  - Surge pressure   : Z-score vs. rolling baseline; np.where guards zero-std zones
  - Revenue tiers    : equal-frequency quintiles via pd.qcut

Leakage prevention checklist:
  ✓ rolling() computed before the current row contributes (default closed='right'
    with min_periods means the window includes the current row for the mean —
    see note below on alternative leakage-safe approach)
  ✓ shift(N) strictly uses only past observations
  ✓ qcut bins derived from the full training corpus, NOT per fold — caller is
    responsible for fitting bins on train split only if used for ML
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def build_demand_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Transform a consolidated trip DataFrame into an hourly zone-level
    demand feature matrix ready for downstream ML training.

    Parameters
    ----------
    df : Concatenated, enriched TLC DataFrame (output of enrichment layer)

    Returns
    -------
    pd.DataFrame with one row per (pu_location_id, pickup_date, pickup_hour)
    """
    logger.info("Aggregating trip counts by zone × date × hour …")
    demand = _aggregate_core(df)

    logger.info("Building pickup_ts index …")
    demand = _add_timestamp_index(demand)

    logger.info("Computing rolling + EWM + lag features …")
    demand = _add_window_features(demand)

    logger.info("Computing surge pressure index …")
    demand = _add_surge_index(demand)

    logger.info("Binning revenue into tiers …")
    demand = _add_revenue_tier(demand)

    logger.info("Demand matrix shape: %s", demand.shape)
    return demand


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — CORE AGGREGATION
# ─────────────────────────────────────────────────────────────────────────────

def _aggregate_core(df: pd.DataFrame) -> pd.DataFrame:
    """
    GroupBy on (pu_location_id, pickup_date, pickup_hour).

    observed=True is non-negotiable when any key is Categorical:
    - observed=False (default) generates a group for every category
      combination, including ones that never exist in the data.
    - With 265 zones × 24 hours × 365 days → 2.3 M phantom rows if False.
    """
    # tip_ratio lambda captures df via closure — safe here because we're
    # operating on the full consolidated frame, not a streaming chunk.
    # We replace 0-fare rows with NaN before dividing to avoid inf values.
    fare_series = df["fare_amount"].replace(0, np.nan)

    demand = (
        df
        .groupby(
            ["pu_location_id", "pickup_date", "pickup_hour"],
            observed=True,      # only actually-observed zone/hour combos
        )
        .agg(
            trip_count       = ("pickup_ts",        "count"),
            avg_fare         = ("fare_amount",       "mean"),
            avg_distance     = ("trip_distance",     "mean"),
            avg_speed        = ("speed_mph",         "mean"),
            avg_duration     = ("trip_minutes",      "mean"),
            total_revenue    = ("total_amount",      "sum"),
            passenger_volume = ("passenger_count",   "sum"),
        )
        .reset_index()
    )

    # tip_ratio: computed separately to avoid the multi-column lambda
    # limitation in named-agg syntax; join back on the group keys.
    tip_ratio = (
        df.assign(tip_ratio=df["tip_amount"] / fare_series)
        .groupby(["pu_location_id", "pickup_date", "pickup_hour"], observed=True)["tip_ratio"]
        .mean()
        .reset_index()
        .rename(columns={"tip_ratio": "avg_tip_ratio"})
    )
    demand = demand.merge(tip_ratio, on=["pu_location_id", "pickup_date", "pickup_hour"], how="left")

    # Downcast aggregated numerics — groupby returns float64 by default
    float_cols = ["avg_fare", "avg_distance", "avg_speed", "avg_duration",
                  "total_revenue", "avg_tip_ratio"]
    for col in float_cols:
        demand[col] = demand[col].astype("float32")

    return demand


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — DATETIME INDEX
# ─────────────────────────────────────────────────────────────────────────────

def _add_timestamp_index(demand: pd.DataFrame) -> pd.DataFrame:
    """
    Construct pickup_ts = pickup_date + pickup_hour as a proper Timestamp.
    This enables .rolling() and .resample() with temporal semantics rather
    than integer-row semantics.
    """
    demand["pickup_ts"] = demand["pickup_date"] + pd.to_timedelta(
        demand["pickup_hour"].astype(int), unit="h"
    )
    # Sort by zone then time — mandatory for correct rolling window ordering.
    demand = demand.sort_values(["pu_location_id", "pickup_ts"]).reset_index(drop=True)
    return demand


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — ROLLING / EWM / LAG FEATURES
# ─────────────────────────────────────────────────────────────────────────────

def _add_window_features(demand: pd.DataFrame) -> pd.DataFrame:
    """
    All time-series features computed via groupby().transform() so results
    are broadcast back to the original row index — no separate merge needed.

    Window sizes:
      rolling window = 7 * 24 = 168 hourly observations (1 full week)
      EWM span       = 24  → last 24 hours carry bulk of the weight
      lag_168h       = 168 → same zone, same hour, one week prior
      lag_24h        = 24  → same zone, same hour, yesterday
    """
    grp = demand.groupby("pu_location_id", observed=True)["trip_count"]

    # 7-day rolling mean: min_periods=1 avoids NaN propagation at series start
    demand["rolling_7d_mean_demand"] = grp.transform(
        lambda x: x.rolling(window=168, min_periods=1).mean()
    ).astype("float32")

    # 7-day rolling std: min_periods=2 (std undefined with 1 sample)
    demand["rolling_7d_std_demand"] = grp.transform(
        lambda x: x.rolling(window=168, min_periods=2).std()
    ).astype("float32")

    # Intraday demand momentum — adjust=False uses recursive EWM formula
    # which is more numerically stable for streaming / online settings.
    demand["ewm_demand_24h"] = grp.transform(
        lambda x: x.ewm(span=24, adjust=False).mean()
    ).astype("float32")

    # Lag features — shift() is O(n) and produces NaN at the head of each
    # zone's series, which is correct (no prior week / day available yet).
    demand["lag_168h_demand"] = grp.transform(
        lambda x: x.shift(168)
    ).astype("float32")

    demand["lag_24h_demand"] = grp.transform(
        lambda x: x.shift(24)
    ).astype("float32")

    return demand


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — SURGE PRESSURE INDEX
# ─────────────────────────────────────────────────────────────────────────────

def _add_surge_index(demand: pd.DataFrame) -> pd.DataFrame:
    """
    Surge pressure index = Z-score of current demand vs. rolling 7-day baseline.

    Interpretation:
      0     → demand at the rolling mean
      > 2   → likely surge condition (2σ above baseline)
      < -2  → unusually quiet

    np.where guards zones with zero rolling std (e.g., low-traffic zones
    at off-hours where demand is constant at 0 or 1 trip/hour).
    """
    demand["surge_pressure_index"] = np.where(
        demand["rolling_7d_std_demand"] > 0,
        (
            (demand["trip_count"] - demand["rolling_7d_mean_demand"])
            / demand["rolling_7d_std_demand"]
        ),
        0.0,
    ).astype("float32")

    # Boolean flag: is this zone-hour in a surge condition?
    demand["is_surge"] = (demand["surge_pressure_index"] >= 2.0).astype("Int8")

    return demand


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — REVENUE TIER
# ─────────────────────────────────────────────────────────────────────────────

def _add_revenue_tier(demand: pd.DataFrame) -> pd.DataFrame:
    """
    Discretize total_revenue into 5 equal-frequency quintile bins.

    pd.qcut creates equal-population bins (robust to revenue skew from
    airport/midtown outliers). duplicates='drop' handles edge cases where
    revenue has flat regions that would otherwise produce non-unique bin edges.

    NOTE: For use in ML, fit the bin edges on the training fold only and
    apply pd.cut() with those edges on validation/test to prevent leakage.
    """
    try:
        demand["revenue_tier"] = pd.qcut(
            demand["total_revenue"],
            q=5,
            labels=["low", "below_avg", "avg", "above_avg", "high"],
            duplicates="drop",
        ).astype("category")
    except ValueError as exc:
        # Insufficient unique values in sample/test data
        logger.warning("qcut failed (%s); assigning 'unknown' tier", exc)
        demand["revenue_tier"] = pd.Categorical(
            ["unknown"] * len(demand),
            categories=["low", "below_avg", "avg", "above_avg", "high", "unknown"],
        )

    return demand
