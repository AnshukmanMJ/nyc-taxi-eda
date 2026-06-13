"""
pipeline/orchestrator.py
========================
Full pipeline orchestration: raw CSVs → Parquet feature matrix.

Stage map
---------
  1. Ingest + clean   — stream_tlc_chunks() → _clean_chunk() per 500 k rows
  2. Enrich           — spatial join (LATLON only) + zone lookup merge
  3. Consolidate      — pd.concat across all monthly frames
  4. Feature matrix   — build_demand_feature_matrix()
  5. Weather join     — join_weather_features() (skippable)
  6. Write Parquet    — pyarrow engine (hard dependency)

Memory strategy
---------------
  Each month is processed, enriched, concatenated to a monthly frame,
  then appended to a list. Only after all months are done do we do the
  full annual concat. Explicit del + gc.collect() between stages prevents
  the GC from holding ~2× peak RSS during the concat phase.
"""
from __future__ import annotations

import gc
import logging
import time
from pathlib import Path

import pandas as pd
import pyarrow  # noqa: F401 — will raise ImportError with helpful message if missing

from pipeline.enrichment import enrich_with_zone_metadata
from pipeline.features import build_demand_feature_matrix
from pipeline.ingestion import stream_tlc_chunks
from pipeline.schema import TLCSchema, detect_schema
from pipeline.weather import join_weather_features

logger = logging.getLogger(__name__)


def run_pipeline(
    data_dir: Path,
    zone_lookup: Path,
    weather_file: Path,
    output_path: Path,
    shapefile_dir: Path | None = None,
    chunksize: int = 500_000,
    skip_weather: bool = False,
    year_min: str = "2015-01-01",
    year_max: str = "2015-12-31",
    dropoff_max: str = "2016-01-01",
) -> pd.DataFrame:
    """
    End-to-end pipeline: monthly TLC CSVs → demand feature matrix Parquet.

    Parameters
    ----------
    data_dir      : Directory containing yellow_tripdata_*.csv files
    zone_lookup   : Path to taxi_zone_lookup.csv
    weather_file  : Path to weather CSV (ignored if skip_weather=True)
    output_path   : Destination .parquet path
    shapefile_dir : Required for lat/lon schema (2015); path to taxi_zones/
    chunksize     : Rows per ingestion chunk
    skip_weather  : Skip weather join (use when weather CSV is unavailable)
    year_min      : Inclusive pickup_ts lower bound
    year_max      : Inclusive pickup_ts upper bound
    dropoff_max   : Inclusive dropoff_ts upper bound
    """
    t0 = time.perf_counter()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    monthly_files = sorted(data_dir.glob("yellow_tripdata_*.csv"))
    if not monthly_files:
        raise FileNotFoundError(
            f"No yellow_tripdata_*.csv files found in {data_dir}.\n"
            "Run: python download_data.py"
        )
    logger.info("Found %d monthly file(s)", len(monthly_files))

    # Detect schema from the first file — all files in a dataset share the same schema
    schema = detect_schema(monthly_files[0])
    logger.info("Detected schema: %s", schema.name)

    if schema == TLCSchema.LATLON and shapefile_dir is None:
        # Auto-discover shapefile next to the zone lookup
        default_shp = zone_lookup.parent / "taxi_zones"
        if default_shp.exists():
            shapefile_dir = default_shp
            logger.info("Auto-resolved shapefile_dir: %s", shapefile_dir)
        else:
            raise ValueError(
                "LATLON schema requires a zone shapefile for spatial join.\n"
                "Run: python download_data.py --skip-kaggle\n"
                "Or pass shapefile_dir explicitly to run_pipeline()."
            )

    # ── Stage 1: Ingest + clean + enrich, month by month ───────────────────
    monthly_frames: list[pd.DataFrame] = []

    for filepath in monthly_files:
        t_month = time.perf_counter()
        logger.info("[INGEST] %s …", filepath.name)

        month_chunks = [
            enrich_with_zone_metadata(
                chunk,
                schema=schema,
                zone_lookup_path=zone_lookup,
                shapefile_dir=shapefile_dir,
            )
            for chunk in stream_tlc_chunks(
                filepath,
                chunksize=chunksize,
                year_min=year_min,
                year_max=year_max,
                dropoff_max=dropoff_max,
            )
        ]

        if not month_chunks:
            logger.warning("  No valid rows in %s — skipping", filepath.name)
            continue

        month_df = pd.concat(month_chunks, ignore_index=True)
        del month_chunks
        gc.collect()

        monthly_frames.append(month_df)
        logger.info(
            "  Done: %d rows, %.1f s",
            len(month_df),
            time.perf_counter() - t_month,
        )

    if not monthly_frames:
        raise RuntimeError("Pipeline produced zero valid rows across all input files.")

    # ── Stage 2: Annual consolidation ──────────────────────────────────────
    logger.info("[CONSOLIDATE] Merging %d monthly frames …", len(monthly_frames))
    full_df = pd.concat(monthly_frames, ignore_index=True)
    del monthly_frames
    gc.collect()
    logger.info("  Annual frame: %d rows × %d cols", *full_df.shape)

    # ── Stage 3: Demand feature matrix ─────────────────────────────────────
    logger.info("[FEATURES] Building demand feature matrix …")
    demand_matrix = build_demand_feature_matrix(full_df)
    del full_df
    gc.collect()
    logger.info("  Feature matrix: %d rows × %d cols", *demand_matrix.shape)

    # ── Stage 4: Weather join (optional) ───────────────────────────────────
    if skip_weather:
        logger.info("[WEATHER] Skipped")
        final_matrix = demand_matrix
    elif not weather_file.exists():
        logger.warning("[WEATHER] %s not found — skipping", weather_file)
        final_matrix = demand_matrix
    else:
        logger.info("[WEATHER] Joining weather features …")
        final_matrix = join_weather_features(demand_matrix, weather_file)
        del demand_matrix
        gc.collect()

    # ── Stage 5: Write Parquet ──────────────────────────────────────────────
    # pyarrow engine is a hard requirement (imported at module top).
    # Parquet preserves the full dtype contract: float32, Int8, category.
    # CSV would silently destroy these on reload.
    logger.info("[OUTPUT] Writing Parquet (pyarrow) → %s", output_path)
    final_matrix.to_parquet(output_path, index=False, engine="pyarrow")

    elapsed = time.perf_counter() - t0
    logger.info(
        "[DONE] %d rows × %d cols written in %.1f s",
        final_matrix.shape[0], final_matrix.shape[1], elapsed,
    )
    return final_matrix
