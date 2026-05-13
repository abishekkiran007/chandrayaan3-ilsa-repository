"""
load_data.py — Data loader for ILSA (Lunar Seismic Activity) data
Chandrayaan-3 | ISRO

Real ILSA CSV columns:
  Time, xTemp, zTemp, yTemp,
  X Coarse Acceleration, Y Coarse Acceleration, Z Coarse Acceleration,
  X Fine Acceleration,   Y Fine Acceleration,   Z Fine Acceleration
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from utils import DATA_DIR, list_data_files

# ── Column name constants (match ISSDC CSV headers exactly) ────────────────────
TIME_COL = "Time"
TEMP_X   = "xTemp"
TEMP_Y   = "yTemp"
TEMP_Z   = "zTemp"
COARSE_X = "X Coarse Acceleration"
COARSE_Y = "Y Coarse Acceleration"
COARSE_Z = "Z Coarse Acceleration"
FINE_X   = "X Fine Acceleration"
FINE_Y   = "Y Fine Acceleration"
FINE_Z   = "Z Fine Acceleration"


def load_ilsa(filepath: str | Path = None) -> pd.DataFrame:
    """
    Load a single ILSA calibrated CSV file.
    If no filepath given, loads the first .csv found in data/ILSA/.

    Returns a cleaned DataFrame with:
      - Time parsed as datetime
      - All acceleration & temperature columns as float64
    """
    if filepath is None:
        files = sorted((DATA_DIR / "ILSA").rglob("*accln*.csv"))
        if not files:
            raise FileNotFoundError(
                "No ILSA CSV files found.\n"
                "→ Download from https://issdc.isro.gov.in\n"
                "→ Place .csv files inside  data/ILSA/"
            )
        filepath = files[0]
        print(f"[load_ilsa] Auto-selected: {Path(filepath).name}")

    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    df = pd.read_csv(filepath, comment="#")
    print(f"[load_ilsa] Loaded {len(df):,} rows  |  columns: {list(df.columns)}")

    # Parse timestamp
    df[TIME_COL] = pd.to_datetime(df[TIME_COL], utc=True, errors="coerce")

    # Ensure numeric columns
    num_cols = [c for c in df.columns if c != TIME_COL]
    df[num_cols] = df[num_cols].apply(pd.to_numeric, errors="coerce")

    # Drop rows where all accelerations are NaN
    df.dropna(subset=[COARSE_X, COARSE_Y, COARSE_Z], how="all", inplace=True)
    df.reset_index(drop=True, inplace=True)

    print(f"[load_ilsa] After cleaning: {len(df):,} rows")
    return df


def load_multiple_ilsa(date_folder: str = None) -> pd.DataFrame:
    """
    Load and concatenate ALL ILSA CSV files from data/ILSA/
    Useful for multi-day analysis.
    """
    folder = DATA_DIR / "ILSA" / date_folder if date_folder else DATA_DIR / "ILSA"
    files  = sorted(folder.rglob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {folder}")

    frames = []
    for f in files:
        try:
            frames.append(load_ilsa(f))
        except Exception as e:
            print(f"[load_multiple] Skipping {f.name}: {e}")

    combined = pd.concat(frames, ignore_index=True).sort_values(TIME_COL)
    print(f"\n[load_multiple] Combined {len(files)} file(s) → {len(combined):,} total rows")
    return combined


def data_summary():
    """Print a summary of available ILSA data files."""
    files = list_data_files("ILSA", extension=".csv")
    total = sum(f.stat().st_size for f in files if f.is_file())
    print("\n📡 ILSA Data Summary")
    print("=" * 40)
    print(f"  CSV Files : {len(files)}")
    print(f"  Total Size: {total / (1024**2):.1f} MB")
    for f in files[:10]:
        print(f"    • {f.name}")
    if len(files) > 10:
        print(f"    ... and {len(files)-10} more")
    print("=" * 40)


if __name__ == "__main__":
    data_summary()
