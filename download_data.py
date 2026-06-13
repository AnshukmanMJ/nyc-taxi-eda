"""
download_data.py
================
One-shot data acquisition for the NYC TLC pipeline.

Downloads:
  1. Kaggle dataset  : elemento/nyc-yellow-taxi-trip-data
                       → data/raw/tlc/yellow_tripdata_2015-*.csv  (12 files)
  2. TLC zone files  : taxi_zone_lookup.csv + taxi_zones shapefile
                       → data/raw/taxi_zone_lookup.csv
                       → data/raw/taxi_zones/  (shapefile for spatial join)

Prerequisites
-------------
  pip install kaggle
  # Place your Kaggle API token at ~/.kaggle/kaggle.json
  # Get it from: https://www.kaggle.com/settings → API → Create New Token

Usage
-----
  python download_data.py                     # download everything
  python download_data.py --skip-kaggle       # re-download zones only
  python download_data.py --skip-zones        # re-download Kaggle only
"""
from __future__ import annotations

import argparse
import io
import logging
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

# ── URL constants ─────────────────────────────────────────────────────────────
KAGGLE_DATASET   = "elemento/nyc-yellow-taxi-trip-data"
ZONE_LOOKUP_URL  = "https://d37ci6vzurychx.cloudfront.net/misc/taxi+_zone_lookup.csv"
ZONE_SHAPES_URL  = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip"

# Fallback mirror for zone lookup (TLC CDN naming is inconsistent)
ZONE_LOOKUP_ALT  = "https://raw.githubusercontent.com/toddwschneider/nyc-taxi-data/master/data/taxi_zone_lookup.csv"


def download_kaggle_dataset(dest_dir: Path) -> None:
    """
    Download the elemento/nyc-yellow-taxi-trip-data dataset via Kaggle CLI.

    Requires:
      - `kaggle` package installed  (pip install kaggle)
      - ~/.kaggle/kaggle.json with your API credentials

    The dataset contains 12 monthly CSVs for 2015 yellow taxi trips.
    Each file is ~1–1.4 GB uncompressed.
    """
    try:
        import kaggle  # noqa: F401  — just check it's importable
    except ImportError:
        logger.error(
            "kaggle package not installed.\n"
            "  pip install kaggle\n"
            "  Then place your API token at ~/.kaggle/kaggle.json\n"
            "  (Download from: https://www.kaggle.com/settings → API)"
        )
        sys.exit(1)

    dest_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading Kaggle dataset: %s  → %s", KAGGLE_DATASET, dest_dir)
    logger.info("  This is ~8 GB compressed; expect 5–15 min depending on bandwidth.")

    result = subprocess.run(
        [
            sys.executable, "-m", "kaggle", "datasets", "download",
            "--dataset", KAGGLE_DATASET,
            "--path", str(dest_dir),
            "--unzip",
        ],
        capture_output=False,   # let kaggle print its own progress
    )
    if result.returncode != 0:
        logger.error("kaggle download failed (exit code %d)", result.returncode)
        sys.exit(result.returncode)

    # Verify at least one monthly file landed
    csvs = list(dest_dir.glob("yellow_tripdata_*.csv"))
    logger.info("  Found %d monthly CSV(s) after download.", len(csvs))
    if not csvs:
        logger.warning(
            "  No yellow_tripdata_*.csv found. "
            "Check that the Kaggle dataset structure matches expectations."
        )


def download_zone_lookup(dest_path: Path) -> None:
    """Download the TLC taxi zone lookup CSV (265 rows, zone metadata)."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading zone lookup CSV → %s", dest_path)

    for url in (ZONE_LOOKUP_URL, ZONE_LOOKUP_ALT):
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                dest_path.write_bytes(resp.read())
            logger.info("  OK (%d bytes)", dest_path.stat().st_size)
            return
        except Exception as exc:
            logger.warning("  %s failed: %s — trying fallback …", url, exc)

    logger.error("Could not download zone lookup from any mirror.")
    sys.exit(1)


def download_zone_shapefile(dest_dir: Path) -> None:
    """
    Download and extract the TLC taxi zone shapefile.

    The shapefile is used by pipeline/spatial.py to assign PULocationID /
    DOLocationID via point-in-polygon spatial join on the lat/lon columns
    present in the 2015 dataset.

    Extracts to: dest_dir/taxi_zones/  (contains .shp, .dbf, .prj, .shx)
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / "taxi_zones"

    if target.exists() and any(target.glob("*.shp")):
        logger.info("Zone shapefile already present at %s — skipping.", target)
        return

    logger.info("Downloading TLC zone shapefile → %s", target)
    try:
        with urllib.request.urlopen(ZONE_SHAPES_URL, timeout=60) as resp:
            data = resp.read()
    except Exception as exc:
        logger.error("Failed to download zone shapefile: %s", exc)
        sys.exit(1)

    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        zf.extractall(target)

    shp_files = list(target.glob("**/*.shp"))
    logger.info("  Extracted %d shapefile(s) to %s", len(shp_files), target)
    if not shp_files:
        logger.error("No .shp file found after extracting zone shapefile ZIP.")
        sys.exit(1)


def check_environment() -> None:
    """Warn about missing optional dependencies before starting a long download."""
    missing = []
    for pkg in ("pyarrow", "geopandas", "shapely"):
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)

    if missing:
        logger.warning(
            "Missing packages required by the pipeline: %s\n"
            "  Install with: pip install %s",
            ", ".join(missing),
            " ".join(missing),
        )


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Download NYC TLC data + zone files",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data-dir",    type=Path, default=Path("data/raw"))
    p.add_argument("--skip-kaggle", action="store_true",
                   help="Skip Kaggle CSV download (re-download zones only)")
    p.add_argument("--skip-zones",  action="store_true",
                   help="Skip zone lookup + shapefile download")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    check_environment()

    if not args.skip_kaggle:
        download_kaggle_dataset(args.data_dir / "tlc")

    if not args.skip_zones:
        download_zone_lookup(args.data_dir / "taxi_zone_lookup.csv")
        download_zone_shapefile(args.data_dir)

    logger.info("\nAll downloads complete. Run the pipeline with:")
    logger.info("  python run_pipeline.py")


if __name__ == "__main__":
    main()
