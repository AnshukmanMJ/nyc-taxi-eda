"""
pipeline/spatial.py
===================
Point-in-polygon spatial join: (lon, lat) → TLC zone ID.

Used only for the 2015 lat/lon schema (TLCSchema.LATLON). Post-2017
data already carries PULocationID / DOLocationID, so this module is
a no-op for that path.

Performance notes
-----------------
GeoPandas sjoin uses an R-tree spatial index over the 265 zone polygons,
so each query is O(log 265) ≈ O(1) per point. Vectorized over a 500 k-row
chunk this runs in roughly 10–20 s, depending on polygon complexity.

The zone GeoDataFrame is loaded once at module level (lazy singleton) so
repeated calls within the same process don't reload the shapefile.

Coordinate reference system
----------------------------
The TLC zone shapefile is in EPSG:2263 (NY State Plane, feet).
Trip lat/lon is WGS-84 (EPSG:4326).
We reproject the zone GDF to EPSG:4326 once at load time — cheaper than
reprojecting every chunk's points to State Plane.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Module-level singleton: loaded once, reused across all chunks
_zone_gdf = None
_zones_path: Path | None = None


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC API
# ─────────────────────────────────────────────────────────────────────────────

def load_zone_geodataframe(shapefile_dir: Path) -> None:
    """
    Load and reproject the TLC zone shapefile into the module singleton.

    Call this once before processing any chunks. Subsequent calls are
    no-ops if the same path is already loaded.

    Parameters
    ----------
    shapefile_dir : Directory containing the extracted taxi_zones shapefile
                    (i.e., data/raw/taxi_zones/)
    """
    global _zone_gdf, _zones_path

    if _zone_gdf is not None and _zones_path == shapefile_dir:
        return  # already loaded

    try:
        import geopandas as gpd
    except ImportError:
        raise ImportError(
            "geopandas is required for spatial join. "
            "Install with: pip install geopandas"
        )

    shp_candidates = list(shapefile_dir.glob("**/*.shp"))
    if not shp_candidates:
        raise FileNotFoundError(
            f"No .shp file found under {shapefile_dir}. "
            "Run download_data.py to fetch the TLC zone shapefile."
        )

    shp_path = shp_candidates[0]
    logger.info("Loading zone shapefile: %s", shp_path)

    zones = gpd.read_file(shp_path)

    # Reproject to WGS-84 so trip lat/lon coordinates match directly
    if zones.crs and zones.crs.to_epsg() != 4326:
        logger.info("  Reprojecting zones: %s → EPSG:4326", zones.crs.to_epsg())
        zones = zones.to_crs(epsg=4326)

    # Retain only what we need downstream
    # The shapefile uses 'LocationID' (matches taxi_zone_lookup.csv)
    id_col = _find_id_column(zones.columns)
    _zone_gdf = zones[[id_col, "geometry"]].rename(columns={id_col: "LocationID"})
    _zones_path = shapefile_dir

    logger.info("  Loaded %d zone polygons", len(_zone_gdf))


def assign_location_ids(
    df: pd.DataFrame,
    shapefile_dir: Path,
    pu_lon_col: str = "pu_lon",
    pu_lat_col: str = "pu_lat",
    do_lon_col: str = "do_lon",
    do_lat_col: str = "do_lat",
) -> pd.DataFrame:
    """
    Assign pu_location_id and do_location_id via spatial join.

    Rows whose coordinates fall outside all zone polygons (e.g. due to GPS
    noise at airports) receive NaN — the downstream enrichment left-join
    will produce NaN borough/zone for those rows, which is correct.

    Parameters
    ----------
    df            : Cleaned chunk with lat/lon columns (internal contract names)
    shapefile_dir : Path containing the TLC .shp file

    Returns
    -------
    df with two new columns: pu_location_id (Int16), do_location_id (Int16)
    """
    load_zone_geodataframe(shapefile_dir)

    try:
        import geopandas as gpd
        from shapely.geometry import Point
    except ImportError:
        raise ImportError(
            "geopandas + shapely are required for spatial join. "
            "Install with: pip install geopandas shapely"
        )

    df = df.copy()
    df["pu_location_id"] = _sjoin_column(
        df, pu_lon_col, pu_lat_col, gpd, Point
    )
    df["do_location_id"] = _sjoin_column(
        df, do_lon_col, do_lat_col, gpd, Point
    )
    return df


# ─────────────────────────────────────────────────────────────────────────────
# INTERNALS
# ─────────────────────────────────────────────────────────────────────────────

def _sjoin_column(
    df: pd.DataFrame,
    lon_col: str,
    lat_col: str,
    gpd,
    Point,
) -> pd.Series:
    """
    Vectorized point-in-polygon join for a single set of lat/lon columns.

    Steps:
      1. Build a GeoDataFrame of trip points (WGS-84)
      2. gpd.sjoin against the preloaded zone polygons (R-tree index)
      3. Extract LocationID, cast to Int16, realign to original index

    Trips that don't fall inside any zone get NaN (Int16 nullable).
    """
    # Build point GeoDataFrame — use only valid (non-NaN) coordinates
    valid_mask = df[lon_col].notna() & df[lat_col].notna()

    if not valid_mask.any():
        return pd.array([pd.NA] * len(df), dtype="Int16")

    pts_df = df.loc[valid_mask, [lon_col, lat_col]].copy()
    # Vectorized Point construction via arrays is ~10x faster than apply(Point)
    pts_gdf = gpd.GeoDataFrame(
        pts_df,
        geometry=gpd.points_from_xy(pts_df[lon_col], pts_df[lat_col]),
        crs="EPSG:4326",
    )

    joined = gpd.sjoin(
        pts_gdf[["geometry"]],
        _zone_gdf,
        how="left",
        predicate="within",
    )

    # sjoin may produce duplicate rows if a point falls on a shared boundary;
    # keep first match only (they're equivalent for boundary cases)
    joined = joined[~joined.index.duplicated(keep="first")]

    # Realign to the full df index (fills NaN for invalid rows)
    result = pd.Series(pd.NA, index=df.index, dtype="Int16")
    result.loc[joined.index] = joined["LocationID"].values

    return result


def _find_id_column(columns: pd.Index) -> str:
    """Find the LocationID column in the shapefile (case-insensitive)."""
    for col in columns:
        if col.lower() in ("locationid", "location_id", "objectid"):
            return col
    # Fallback: first non-geometry integer-looking column
    for col in columns:
        if col.lower() != "geometry":
            return col
    raise ValueError("Cannot identify LocationID column in zone shapefile.")
