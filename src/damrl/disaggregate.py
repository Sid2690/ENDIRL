"""Daily rainfall to hourly, by the method of fragments.

wgen is a Richardson-type daily generator and cannot produce sub-daily values.
Rather than replace it, each simulated daily total is given the shape of a real
observed day: an ERA5 24-hour profile is drawn from days of similar month and
depth, normalised, and rescaled to the simulated total.

The daily totals are therefore preserved exactly, while the within-day
structure comes from observed storms.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from damrl.config import DATA_DIR

ERA5_HOURLY = DATA_DIR / "era5_hourly_aji_iv.csv"
WET_MM = 0.1
DEPTH_EDGES = [0.1, 1.0, 5.0, 10.0, 25.0, 50.0, 100.0, np.inf]
MIN_POOL = 20      # below this, fall back to a wider match


@lru_cache(maxsize=2)
def _fragment_pools(path: str = str(ERA5_HOURLY)) -> tuple:
    """Build the library of observed 24-hour rainfall shapes.

    Args:
        path: ERA5 hourly CSV.

    Returns:
        Tuple of (fragments, months, bands): an (n, 24) array of profiles that
        each sum to 1, plus the month and depth band of every profile.

    Raises:
        FileNotFoundError: if the ERA5 record is missing.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"{p} not found - run:  uv run python scripts/fetch_era5.py --hourly"
        )
    df = pd.read_csv(p, parse_dates=["datetime"])
    df["date"] = df["datetime"].dt.floor("D")
    df["hour"] = df["datetime"].dt.hour

    wide = df.pivot_table(index="date", columns="hour", values="precipitation",
                          aggfunc="sum").reindex(columns=range(24), fill_value=0.0)
    totals = wide.sum(axis=1)
    wet = totals > WET_MM
    frag = wide[wet].to_numpy() / totals[wet].to_numpy()[:, None]
    months = wide.index[wet].month.to_numpy()
    bands = np.digitize(totals[wet].to_numpy(), DEPTH_EDGES) - 1
    return frag, months, bands


def disaggregate_day(total_mm: float, month: int, rng: np.random.Generator) -> np.ndarray:
    """Spread one day's rainfall over 24 hours.

    Args:
        total_mm: the day's rainfall total in mm.
        month: calendar month, used to match the season's storm structure.
        rng: generator used to pick the fragment.

    Returns:
        Array of 24 hourly depths in mm summing to total_mm.
    """
    if total_mm <= WET_MM:
        out = np.zeros(24)
        out[0] = max(total_mm, 0.0)
        return out

    frag, months, bands = _fragment_pools()
    band = int(np.digitize(total_mm, DEPTH_EDGES) - 1)

    pick = (months == month) & (bands == band)
    if pick.sum() < MIN_POOL:
        pick = months == month
    if pick.sum() < MIN_POOL:
        pick = bands == band
    if pick.sum() < MIN_POOL:
        pick = np.ones(len(frag), dtype=bool)

    idx = int(rng.choice(np.flatnonzero(pick)))
    return frag[idx] * total_mm


def disaggregate_year(daily_mm: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Spread a year of daily totals over hourly values.

    Args:
        daily_mm: 365 daily totals in mm.
        rng: generator used to pick fragments.

    Returns:
        Array of 8760 hourly depths in mm.
    """
    doy_month = pd.to_datetime(
        pd.Series(range(1, len(daily_mm) + 1)), format="%j", errors="coerce"
    ).dt.month.to_numpy()
    return np.concatenate([
        disaggregate_day(float(v), int(m), rng)
        for v, m in zip(daily_mm, doy_month)
    ])
