"""
utils.py — Common helper functions for Chandrayaan-3 Data Repository
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path

# ── Project paths ──────────────────────────────────────────────────────────────
ROOT_DIR    = Path(__file__).resolve().parent.parent
DATA_DIR    = ROOT_DIR / "data"
OUTPUTS_DIR = ROOT_DIR / "outputs"
OUTPUTS_DIR.mkdir(exist_ok=True)


# ── Data loaders ───────────────────────────────────────────────────────────────
def load_csv(filepath: str | Path, **kwargs) -> pd.DataFrame:
    """Load a CSV / TAB-delimited file and return a DataFrame."""
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")
    sep = "\t" if filepath.suffix.lower() in (".tab", ".tsv") else ","
    kwargs.setdefault("sep", sep)
    kwargs.setdefault("comment", "#")
    df = pd.read_csv(filepath, **kwargs)
    print(f"[load_csv] Loaded {len(df)} rows from {filepath.name}")
    return df


def load_fits(filepath: str | Path):
    """Load a FITS file using Astropy and return the HDUList."""
    try:
        from astropy.io import fits
    except ImportError:
        raise ImportError("astropy is required to load FITS files. Run: pip install astropy")
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")
    hdul = fits.open(filepath)
    print(f"[load_fits] Opened {filepath.name} — {len(hdul)} HDU(s)")
    return hdul


def list_data_files(instrument: str, extension: str = None) -> list[Path]:
    """List all data files for a given instrument folder."""
    folder = DATA_DIR / instrument
    if not folder.exists():
        print(f"[list_data_files] Folder not found: {folder}")
        return []
    pattern = f"*{extension}" if extension else "*"
    files = sorted(folder.glob(pattern))
    print(f"[list_data_files] Found {len(files)} file(s) in {instrument}/")
    return files


# ── Plotting helpers ────────────────────────────────────────────────────────────
ISRO_COLORS = {
    "primary":   "#003087",   # Deep ISRO blue
    "secondary": "#FF6B00",   # Saffron orange
    "accent":    "#F5C518",   # Golden yellow
    "light":     "#E8F0FE",
    "dark":      "#1A1A2E",
}


def set_plot_style():
    """Apply a consistent dark-space themed style to all matplotlib plots."""
    plt.rcParams.update({
        "figure.facecolor":  "#0D1117",
        "axes.facecolor":    "#161B22",
        "axes.edgecolor":    "#30363D",
        "axes.labelcolor":   "#C9D1D9",
        "axes.grid":         True,
        "grid.color":        "#21262D",
        "grid.linestyle":    "--",
        "grid.alpha":        0.5,
        "xtick.color":       "#8B949E",
        "ytick.color":       "#8B949E",
        "text.color":        "#C9D1D9",
        "legend.facecolor":  "#161B22",
        "legend.edgecolor":  "#30363D",
        "font.family":       "DejaVu Sans",
        "font.size":         11,
        "axes.titlesize":    14,
        "axes.titleweight":  "bold",
        "figure.dpi":        120,
    })


def save_figure(fig: plt.Figure, filename: str, subdir: str = ""):
    """Save a figure to the outputs directory."""
    out_path = OUTPUTS_DIR / subdir
    out_path.mkdir(parents=True, exist_ok=True)
    full_path = out_path / filename
    fig.savefig(full_path, bbox_inches="tight", dpi=150)
    print(f"[save_figure] Saved → {full_path}")
    return full_path


# ── Statistics helpers ──────────────────────────────────────────────────────────
def basic_stats(series: pd.Series, label: str = ""):
    """Print basic descriptive statistics for a numeric series."""
    tag = f"[{label}] " if label else ""
    print(f"\n{tag}── Basic Statistics ──────────────")
    print(f"  Count   : {series.count()}")
    print(f"  Mean    : {series.mean():.4f}")
    print(f"  Std Dev : {series.std():.4f}")
    print(f"  Min     : {series.min():.4f}")
    print(f"  Max     : {series.max():.4f}")
    print(f"  Median  : {series.median():.4f}")
    print("─" * 38)


def normalize(series: pd.Series) -> pd.Series:
    """Min-max normalize a numeric series to [0, 1]."""
    mn, mx = series.min(), series.max()
    if mx == mn:
        return pd.Series(np.zeros(len(series)), index=series.index)
    return (series - mn) / (mx - mn)
