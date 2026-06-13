"""
utils/generate_summary.py
=========================
Reads the pipeline Parquet output and generates nyc_taxi_summary.json
for the Next.js frontend dashboard.

When --synthetic is passed (or no Parquet exists), generates a realistic
demo JSON so the frontend works without running the full pipeline first.

Usage
-----
  # From real pipeline output:
  python utils/generate_summary.py

  # Synthetic demo data (no pipeline run needed):
  python utils/generate_summary.py --synthetic

  # Custom paths:
  python utils/generate_summary.py \
      --parquet data/processed/demand_feature_matrix.parquet \
      --out     frontend/public/nyc_taxi_summary.json
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Zone names sampled from real TLC data (for realistic demo labels)
SAMPLE_ZONES = {
    1:  ("EWR",       "Newark Airport",            "Airports"),
    4:  ("Manhattan", "Alphabet City",              "Yellow Zone"),
    13: ("Manhattan", "Battery Park",               "Yellow Zone"),
    24: ("Manhattan", "Bloomingdale",               "Yellow Zone"),
    41: ("Manhattan", "Central Park",               "Yellow Zone"),
    43: ("Manhattan", "Central Harlem",             "Yellow Zone"),
    48: ("Manhattan", "Clinton East",               "Yellow Zone"),
    68: ("Manhattan", "East Chelsea",               "Yellow Zone"),
    74: ("Manhattan", "East Harlem North",          "Yellow Zone"),
    79: ("Manhattan", "East Village",               "Yellow Zone"),
    87: ("Manhattan", "Financial District North",   "Yellow Zone"),
    88: ("Manhattan", "Financial District South",   "Yellow Zone"),
    107:("Manhattan", "Gramercy",                   "Yellow Zone"),
    113:("Manhattan", "Greenwich Village North",    "Yellow Zone"),
    114:("Manhattan", "Greenwich Village South",    "Yellow Zone"),
    125:("Manhattan", "Hudson Sq",                  "Yellow Zone"),
    132:("Queens",    "JFK Airport",                "Airports"),
    138:("Queens",    "LaGuardia Airport",          "Airports"),
    142:("Manhattan", "Lincoln Square East",        "Yellow Zone"),
    148:("Manhattan", "Lower East Side",            "Yellow Zone"),
    151:("Manhattan", "Manhattan Valley",           "Yellow Zone"),
    161:("Manhattan", "Midtown Center",             "Yellow Zone"),
    162:("Manhattan", "Midtown East",               "Yellow Zone"),
    163:("Manhattan", "Midtown North",              "Yellow Zone"),
    164:("Manhattan", "Midtown South",              "Yellow Zone"),
    170:("Manhattan", "Murray Hill",                "Yellow Zone"),
    186:("Manhattan", "Penn Station/Madison Sq W",  "Yellow Zone"),
    211:("Manhattan", "SoHo",                       "Yellow Zone"),
    224:("Manhattan", "Times Sq/Theatre District",  "Yellow Zone"),
    229:("Manhattan", "Turtle Bay/United Nations",  "Yellow Zone"),
    236:("Manhattan", "Upper East Side North",      "Yellow Zone"),
    237:("Manhattan", "Upper East Side South",      "Yellow Zone"),
    239:("Manhattan", "Upper West Side North",      "Yellow Zone"),
    263:("Manhattan", "Yorkville East",             "Yellow Zone"),
    264:("Manhattan", "Yorkville West",             "Yellow Zone"),
}


def from_parquet(parquet_path: Path) -> dict:
    """Build the summary dict from the real pipeline Parquet output."""
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        raise ImportError(
            "pyarrow required to read Parquet. "
            "Install with: pip install pyarrow"
        )

    logger.info("Reading Parquet: %s", parquet_path)
    df = pd.read_parquet(parquet_path, engine="pyarrow")
    if "pickup_dow" not in df.columns:
        df["pickup_dow"] = pd.to_datetime(df["pickup_date"]).dt.dayofweek
    return _build_summary(df, synthetic=False)


def synthetic_summary() -> dict:
    """Generate a realistic demo summary without any real data."""
    logger.info("Generating synthetic summary …")
    rng = np.random.default_rng(42)
    df = _make_synthetic_demand(rng)
    return _build_summary(df, synthetic=True)


# ─────────────────────────────────────────────────────────────────────────────
# SUMMARY BUILDER
# ─────────────────────────────────────────────────────────────────────────────

def _build_summary(df: pd.DataFrame, synthetic: bool) -> dict:
    boroughs = ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"]

    # ── KPIs ─────────────────────────────────────────────────────────────────
    total_trips    = int(df["trip_count"].sum())
    total_revenue  = float(df["total_revenue"].sum())
    avg_fare       = float(df["avg_fare"].mean())
    surge_rows     = int((df["surge_pressure_index"] >= 2.0).sum())
    surge_pct      = round(surge_rows / len(df) * 100, 1)

    # ── Hourly demand pattern ─────────────────────────────────────────────────
    hourly = (
        df.groupby("pickup_hour", observed=True)
        .agg(avg_trips=("trip_count", "mean"), total_trips=("trip_count", "sum"))
        .reset_index()
    )
    peak_hour = int(hourly.loc[hourly["avg_trips"].idxmax(), "pickup_hour"])
    hourly_list = [
        {
            "hour": int(r["pickup_hour"]),
            "label": f"{int(r['pickup_hour']):02d}:00",
            "avg_trips": round(float(r["avg_trips"]), 1),
            "is_peak": int(r["pickup_hour"]) in {7, 8, 9, 17, 18, 19, 22, 23},
        }
        for _, r in hourly.iterrows()
    ]

    # ── Day-of-week pattern ───────────────────────────────────────────────────
    DOW_LABELS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    dow = (
        df.groupby("pickup_dow", observed=True)["trip_count"]
        .mean().reset_index()
        .rename(columns={"trip_count": "avg_trips"})
    )
    dow_list = [
        {"dow": int(r["pickup_dow"]), "label": DOW_LABELS[int(r["pickup_dow"])],
         "avg_trips": round(float(r["avg_trips"]), 1)}
        for _, r in dow.iterrows()
    ]

    # ── Top surge zones ───────────────────────────────────────────────────────
    zone_surge = (
        df.groupby("pu_location_id", observed=True)
        .agg(
            avg_surge=("surge_pressure_index", "mean"),
            surge_hours=("is_surge", "sum"),
            total_trips=("trip_count", "sum"),
            avg_fare=("avg_fare", "mean"),
        )
        .reset_index()
        .sort_values("avg_surge", ascending=False)
        .head(20)
    )
    top_surge = []
    for _, r in zone_surge.iterrows():
        zid = int(r["pu_location_id"])
        borough, zone_name, svc = SAMPLE_ZONES.get(zid, ("Unknown", f"Zone {zid}", "Boro Zone"))
        top_surge.append({
            "zone_id": zid,
            "zone_name": zone_name,
            "borough": borough,
            "service_zone": svc,
            "avg_surge_index": round(float(r["avg_surge"]), 3),
            "surge_hours": int(r["surge_hours"]),
            "total_trips": int(r["total_trips"]),
            "avg_fare": round(float(r["avg_fare"]), 2),
        })

    # ── Borough breakdown ─────────────────────────────────────────────────────
    borough_col = "pu_borough" if "pu_borough" in df.columns else None
    if borough_col:
        borough_agg = (
            df.groupby(borough_col, observed=True)
            .agg(
                total_trips=("trip_count", "sum"),
                total_revenue=("total_revenue", "sum"),
                avg_fare=("avg_fare", "mean"),
                surge_hours=("is_surge", "sum"),
            )
            .reset_index()
        )
        borough_list = [
            {
                "borough": str(r[borough_col]),
                "total_trips": int(r["total_trips"]),
                "total_revenue": round(float(r["total_revenue"]), 2),
                "avg_fare": round(float(r["avg_fare"]), 2),
                "surge_hours": int(r["surge_hours"]),
            }
            for _, r in borough_agg.iterrows()
        ]
    else:
        borough_list = []

    # ── Revenue tiers ─────────────────────────────────────────────────────────
    tier_counts = df["revenue_tier"].value_counts().to_dict()
    tier_order = ["low", "below_avg", "avg", "above_avg", "high"]
    revenue_tiers = [
        {"tier": t, "count": int(tier_counts.get(t, 0))}
        for t in tier_order
    ]

    # ── Weather impact ─────────────────────────────────────────────────────────
    weather_impact: list[dict] = []
    if "condition" in df.columns:
        weather_agg = (
            df.groupby("condition", observed=True)
            .agg(avg_trips=("trip_count", "mean"), avg_fare=("avg_fare", "mean"))
            .reset_index()
        )
        weather_impact = [
            {
                "condition": str(r["condition"]),
                "avg_trips": round(float(r["avg_trips"]), 1),
                "avg_fare": round(float(r["avg_fare"]), 2),
            }
            for _, r in weather_agg.iterrows()
        ]

    # ── Surge pressure distribution (histogram) ───────────────────────────────
    counts, edges = np.histogram(
        df["surge_pressure_index"].dropna().clip(-3, 6), bins=20
    )
    surge_hist = [
        {"bin": round(float(edges[i]), 2), "count": int(counts[i])}
        for i in range(len(counts))
    ]

    return {
        "meta": {
            "year": 2015,
            "synthetic": synthetic,
            "total_matrix_rows": len(df),
            "zone_count": int(df["pu_location_id"].nunique()),
            "date_range": [
                str(df["pickup_date"].min())[:10] if "pickup_date" in df.columns else "2015-01-01",
                str(df["pickup_date"].max())[:10] if "pickup_date" in df.columns else "2015-12-31",
            ],
            "boroughs": boroughs,
        },
        "pipeline_stats": {
            "baseline_mb": 26000,
            "optimized_mb": 4700,
            "memory_reduction_pct": 81.9,
            "feature_count": len(df.columns),
            "schema": _schema_rows(),
            "pipeline_stages": _pipeline_stages(),
        },
        "kpis": {
            "total_trips": total_trips,
            "total_revenue": round(total_revenue, 2),
            "avg_fare": round(avg_fare, 2),
            "surge_rows": surge_rows,
            "surge_pct": surge_pct,
            "peak_hour": peak_hour,
        },
        "hourly_demand": hourly_list,
        "dow_pattern": dow_list,
        "top_surge_zones": top_surge,
        "borough_breakdown": borough_list,
        "revenue_tiers": revenue_tiers,
        "weather_impact": weather_impact,
        "surge_histogram": surge_hist,
    }


# ─────────────────────────────────────────────────────────────────────────────
# STATIC METADATA
# ─────────────────────────────────────────────────────────────────────────────

def _schema_rows() -> list[dict]:
    return [
        {"col": "pu_location_id",           "dtype": "Int16",   "desc": "TLC pickup zone (1–265); derived via spatial join from lat/lon"},
        {"col": "pickup_date",              "dtype": "datetime64", "desc": "Pickup date (normalized to midnight)"},
        {"col": "pickup_hour",              "dtype": "Int8",    "desc": "Hour of pickup (0–23)"},
        {"col": "pickup_dow",               "dtype": "Int8",    "desc": "Day of week (0=Mon, 6=Sun)"},
        {"col": "is_weekend",               "dtype": "Int8",    "desc": "1 if Sat/Sun, 0 otherwise"},
        {"col": "trip_count",               "dtype": "int64",   "desc": "Number of pickups in zone-hour cell"},
        {"col": "avg_fare",                 "dtype": "float32", "desc": "Mean fare amount (USD)"},
        {"col": "avg_distance",             "dtype": "float32", "desc": "Mean trip distance (miles)"},
        {"col": "avg_speed",                "dtype": "float32", "desc": "Mean speed (mph)"},
        {"col": "avg_duration",             "dtype": "float32", "desc": "Mean trip duration (minutes)"},
        {"col": "total_revenue",            "dtype": "float32", "desc": "Sum of total_amount (USD)"},
        {"col": "passenger_volume",         "dtype": "float32", "desc": "Sum of passenger_count"},
        {"col": "avg_tip_ratio",            "dtype": "float32", "desc": "Mean tip / fare ratio"},
        {"col": "rolling_7d_mean_demand",   "dtype": "float32", "desc": "7-day (168h) rolling mean trip count"},
        {"col": "rolling_7d_std_demand",    "dtype": "float32", "desc": "7-day rolling std trip count"},
        {"col": "ewm_demand_24h",           "dtype": "float32", "desc": "EWM demand momentum, span=24h"},
        {"col": "lag_168h_demand",          "dtype": "float32", "desc": "Demand at same hour 1 week prior (shift=168)"},
        {"col": "lag_24h_demand",           "dtype": "float32", "desc": "Demand at same hour yesterday (shift=24)"},
        {"col": "surge_pressure_index",     "dtype": "float32", "desc": "Z-score vs rolling 7-day baseline"},
        {"col": "is_surge",                 "dtype": "Int8",    "desc": "1 if surge_pressure_index ≥ 2σ"},
        {"col": "revenue_tier",             "dtype": "category","desc": "Equal-frequency quintile: low→high"},
        {"col": "temp_f",                   "dtype": "float32", "desc": "Hourly temperature (°F)"},
        {"col": "precip_in",                "dtype": "float32", "desc": "Hourly precipitation (inches)"},
        {"col": "wind_mph",                 "dtype": "float32", "desc": "Wind speed (mph)"},
        {"col": "condition",                "dtype": "category","desc": "Weather condition: Clear/Rain/Snow/Ice"},
    ]


def _pipeline_stages() -> list[dict]:
    return [
        {"num": "01", "title": "Ingest & Profile",     "tag": "pyarrow",  "color": "#22d3ee",
         "stat": "55 M rows · 12 monthly CSVs",
         "desc": "PyArrow-backed pd.read_csv with explicit dtype contracts. chunksize=500k prevents full 12GB allocation."},
        {"num": "02", "title": "Schema Detection",     "tag": "pandas",   "color": "#a78bfa",
         "stat": "LATLON schema auto-detected",
         "desc": "Header inspection routes 2015 lat/lon data through spatial join; 2017+ LocationID data skips it."},
        {"num": "03", "title": "Spatial Join",         "tag": "geopandas","color": "#fbbf24",
         "stat": "lon/lat → 265 TLC zones",
         "desc": "GeoPandas R-tree point-in-polygon. Zones loaded once as singleton; NYC bounds pre-filter reduces candidates."},
        {"num": "04", "title": "Zone Enrichment",      "tag": "pandas",   "color": "#f472b6",
         "stat": "Borough · Zone · Service Zone",
         "desc": "Left-join zone lookup on location IDs. Post-merge categorical casting achieves 95% column-level RAM reduction."},
        {"num": "05", "title": "Feature Matrix",       "tag": "numpy",    "color": "#4ade80",
         "stat": "25 features · zero Python loops",
         "desc": "GroupBy zone×date×hour. Rolling 7-day mean/std, EWM span=24, lag-168/24, surge pressure Z-score, qcut quintiles."},
        {"num": "06", "title": "Weather Join + Output","tag": "parquet",  "color": "#fb923c",
         "stat": "Parquet · dtype-preserving",
         "desc": "NOAA hourly weather reindexed + ffill imputed. Parquet output via PyArrow preserves float32/Int8/category."},
    ]


# ─────────────────────────────────────────────────────────────────────────────
# SYNTHETIC DEMAND FRAME (for demo mode)
# ─────────────────────────────────────────────────────────────────────────────

def _make_synthetic_demand(rng: np.random.Generator) -> pd.DataFrame:
    """Generate a plausible-looking demand matrix for demo purposes."""
    zone_ids = list(SAMPLE_ZONES.keys())
    hours = range(24)
    dates = pd.date_range("2015-01-01", "2015-12-31", freq="D")

    rows = []
    for zone in zone_ids:
        borough = SAMPLE_ZONES[zone][0]
        base = 80 if borough == "Manhattan" else 20 if borough == "Queens" else 10

        # Generate hourly zone-level demand with realistic patterns
        zone_dates = sorted(pd.DatetimeIndex(rng.choice(dates, size=min(len(dates), 120), replace=False)))
        for date in zone_dates:
            ts = pd.Timestamp(date)
            for hour in hours:
                # Rush hour boost
                rush = 1.6 if hour in (7, 8, 9, 17, 18, 19) else 1.0
                # Nightlife boost Fri/Sat
                night = 1.3 if (ts.dayofweek >= 4 and hour in (22, 23, 0, 1)) else 1.0
                tc = max(1, int(rng.poisson(base * rush * night * rng.uniform(0.7, 1.3))))
                fare = 12.0 + rng.normal(0, 3)
                rows.append({
                    "pu_location_id": zone,
                    "pu_borough": borough,
                    "pickup_date": ts.normalize(),
                    "pickup_hour": hour,
                    "pickup_dow": ts.dayofweek,
                    "trip_count": tc,
                    "avg_fare": round(max(3, fare), 2),
                    "avg_distance": round(max(0.5, rng.normal(3, 1.5)), 2),
                    "avg_speed": round(max(5, rng.normal(16, 4)), 2),
                    "avg_duration": round(max(2, rng.normal(15, 5)), 2),
                    "total_revenue": round(tc * max(3, fare) * 1.15, 2),
                    "passenger_volume": tc * rng.integers(1, 3),
                    "avg_tip_ratio": round(max(0, rng.normal(0.15, 0.05)), 3),
                    "pickup_ts": pd.Timestamp(date) + pd.Timedelta(hours=hour),
                })

    df = pd.DataFrame(rows)

    # Rolling / lag / surge features (simplified)
    df = df.sort_values(["pu_location_id", "pickup_ts"]).reset_index(drop=True)
    grp = df.groupby("pu_location_id")["trip_count"]
    df["rolling_7d_mean_demand"] = grp.transform(lambda x: x.rolling(168, min_periods=1).mean()).astype("float32")
    df["rolling_7d_std_demand"]  = grp.transform(lambda x: x.rolling(168, min_periods=2).std()).astype("float32")
    df["ewm_demand_24h"]         = grp.transform(lambda x: x.ewm(span=24, adjust=False).mean()).astype("float32")
    df["lag_168h_demand"]        = grp.transform(lambda x: x.shift(168)).astype("float32")
    df["lag_24h_demand"]         = grp.transform(lambda x: x.shift(24)).astype("float32")

    df["surge_pressure_index"] = np.where(
        df["rolling_7d_std_demand"] > 0,
        (df["trip_count"] - df["rolling_7d_mean_demand"]) / df["rolling_7d_std_demand"],
        0.0,
    ).astype("float32")
    df["is_surge"] = (df["surge_pressure_index"] >= 2.0).astype("Int8")

    try:
        df["revenue_tier"] = pd.qcut(df["total_revenue"], q=5,
                                     labels=["low","below_avg","avg","above_avg","high"],
                                     duplicates="drop").astype("category")
    except Exception:
        df["revenue_tier"] = "avg"

    # Weather
    conds = rng.choice(["Clear", "Rain", "Snow/Ice"], size=len(df), p=[0.70, 0.20, 0.10])
    df["condition"] = pd.Categorical(conds)
    df["temp_f"]    = (rng.normal(52, 20, len(df))).clip(10, 100).astype("float32")
    df["precip_in"] = np.where(conds == "Clear", 0.0, rng.exponential(0.05, len(df))).astype("float32")
    df["wind_mph"]  = rng.exponential(8, len(df)).clip(0, 50).astype("float32")

    return df


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate frontend summary JSON")
    p.add_argument("--parquet",   type=Path, default=Path("data/processed/demand_feature_matrix.parquet"))
    p.add_argument("--out",       type=Path, default=Path("frontend/public/nyc_taxi_summary.json"))
    p.add_argument("--synthetic", action="store_true", default=False,
                   help="Generate synthetic demo data (no Parquet needed)")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
    args = _parse_args()

    if args.synthetic or not args.parquet.exists():
        if not args.synthetic:
            logger.warning("Parquet not found at %s — generating synthetic summary", args.parquet)
        summary = synthetic_summary()
    else:
        summary = from_parquet(args.parquet)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2, default=str)

    logger.info("Written → %s  (%d bytes)", args.out, args.out.stat().st_size)


if __name__ == "__main__":
    main()
