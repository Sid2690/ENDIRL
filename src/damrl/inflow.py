"""Rainfall -> reservoir inflow, and synthetic years for training.

Rainfall comes from the ERA5 hourly record at the dam, fetched by
scripts/fetch_era5.py --hourly. The runoff model is a coefficient plus linear routing,
a placeholder for a calibrated rainfall-runoff model; its coefficient is the
single largest unknown in the whole environment.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from damrl.config import DATA_DIR
from damrl.reservoir import MCM_PER_M3S_DAY

ERA5_CSV = DATA_DIR / "era5_hourly_aji_iv.csv"


def load_rainfall(dam_lat: float = 0.0, dam_lon: float = 0.0,
                  path: Path = ERA5_CSV,
                  years: list[int] | None = None) -> pd.DataFrame:
    """Daily rainfall at the dam from the ERA5 record.

    Args:
        dam_lat: unused; the CSV is already a single point at the dam.
        dam_lon: unused; kept so callers need not change.
        path: ERA5 hourly CSV written by scripts/fetch_era5.py --hourly;
            summed to daily totals.
        years: years to keep; the whole record when None.

    Returns:
        Frame with `date`, `year` and `rain_mm` columns.

    Raises:
        FileNotFoundError: if the ERA5 record has not been fetched.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found - run:  "
            "uv run python scripts/fetch_era5.py --hourly"
        )
    df = pd.read_csv(path, parse_dates=["datetime"])
    df["date"] = df["datetime"].dt.floor("D")
    daily = (df.groupby("date")["precipitation"].sum()
             .rename("rain_mm").reset_index())
    daily["year"] = daily["date"].dt.year
    if years is not None:
        daily = daily[daily["year"].isin(set(years))]
    daily["rain_mm"] = daily["rain_mm"].fillna(0.0).clip(lower=0.0)
    return daily[["date", "year", "rain_mm"]].reset_index(drop=True)


def rainfall_to_inflow(rain_mm: np.ndarray, mcm_per_mm: float = 0.1793,
                       lag_days: float = 1.0, baseflow_m3s: float = 0.0,
                       steps_per_day: int = 1) -> np.ndarray:
    """Inflow per step in MCM, taken as proportional to catchment rainfall.

    Catchment area and runoff coefficient are folded into one scale factor.
    A short linear reservoir spreads each step's runoff over the following ones.

    Args:
        rain_mm: rainfall in mm per step.
        mcm_per_mm: inflow in MCM produced per mm of rainfall.
        lag_days: time constant in days of the routing reservoir.
        baseflow_m3s: constant baseflow in m3/s added to every step.
        steps_per_day: 1 for daily series, 24 for hourly.

    Returns:
        Inflow in MCM per step, the same length as rain_mm.
    """
    direct = rain_mm * mcm_per_mm

    lag_steps = lag_days * steps_per_day
    if lag_steps > 0:
        k = np.exp(-np.arange(0, int(4 * lag_steps) + 1) / max(lag_steps, 1e-9))
        k /= k.sum()
        direct = np.convolve(direct, k)[: len(direct)]

    return direct + baseflow_m3s * MCM_PER_M3S_DAY / steps_per_day


def build_inflow_series(dam_lat: float, dam_lon: float, cfg) -> pd.DataFrame:
    """Observed daily rainfall and the inflow implied by it.

    Args:
        dam_lat: dam latitude in degrees.
        dam_lon: dam longitude in degrees.
        cfg: loaded Config, whose `inflow` section holds the scale factors.

    Returns:
        Frame with `date`, `year`, `rain_mm` and `inflow_mcm` columns.
    """
    df = load_rainfall(dam_lat, dam_lon)
    df["inflow_mcm"] = rainfall_to_inflow(
        df["rain_mm"].to_numpy(),
        mcm_per_mm=cfg.inflow["mcm_per_mm"],
        lag_days=cfg.inflow["lag_days"],
        baseflow_m3s=cfg.inflow["baseflow_m3s"],
    )
    return df


class WeatherGenerator:
    """Block-bootstrap generator for new rainfall years.

    Wet spells are autocorrelated, so sampling days independently destroys the
    structure that matters — a monsoon is a sequence of multi-day bursts. This
    resamples contiguous blocks (default two weeks) from the observed record,
    matched by time of year, which preserves seasonality and spell length while
    still producing years that never occurred.

    It cannot invent events larger than those observed. For extreme-tail
    training, scale a sampled year with ``intensity``.
    """

    def __init__(self, rain: pd.DataFrame, block_days: int = 14, seed: int = 0):
        """Index the observed record into blocks keyed by day of year.

        Args:
            rain: frame with `date` and `rain_mm` columns.
            block_days: length in days of each resampled block.
            seed: seed for the block-picking RNG.
        """
        self.rng = np.random.default_rng(seed)
        self.block_days = block_days
        df = rain.copy()
        df["doy"] = df["date"].dt.dayofyear.clip(upper=365)
        self.by_doy: dict[int, list[np.ndarray]] = {}
        values = df["rain_mm"].to_numpy()
        doys = df["doy"].to_numpy()
        for start in range(0, len(df) - block_days):
            self.by_doy.setdefault(int(doys[start]), []).append(
                values[start : start + block_days]
            )

    def sample_year(self, days: int = 365, intensity: float = 1.0) -> np.ndarray:
        """Assemble a synthetic year from resampled blocks.

        Args:
            days: length of the year to generate.
            intensity: multiplier applied to every day, for tail training.

        Returns:
            Daily rainfall in mm, length `days`.
        """
        out, doy = [], 1
        while len(out) < days:
            pool = self.by_doy.get(doy)
            if not pool:                      # near the record's edges
                pool = self.by_doy[min(self.by_doy, key=lambda d: abs(d - doy))]
            block = pool[self.rng.integers(len(pool))]
            out.extend(block.tolist())
            doy = (doy + self.block_days - 1) % 365 + 1
        return np.asarray(out[:days]) * intensity
