"""Reservoir state: the level <-> storage curve and the water balance.

Level, storage and surface area are interpolated from the surveyed table in data/.
The table ends below FRL, so levels above it are extrapolated from its top rows.
"""

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from damrl.config import DATA_DIR, REPO_ROOT

MCM_PER_M3S_DAY = 0.0864   # 1 m3/s sustained for a day = 0.0864 MCM
MCM_PER_M3S_HOUR = MCM_PER_M3S_DAY / 24.0

CURVE_CSV = DATA_DIR / "Aji-4 Storage-Elevation Curve.csv"
EXTRAP_FIT_POINTS = 30     # top rows regressed to extend the curve above its range


@lru_cache(maxsize=4)
def load_curve(path: str | Path = CURVE_CSV) -> tuple[np.ndarray, ...]:
    """Read the surveyed storage-elevation-area table.

    Args:
        path: CSV with Level_m, Storage_MCM and Area_km2 columns.

    Returns:
        Tuple of level in m, storage in MCM and area in km2, sorted by level.

    Raises:
        FileNotFoundError: if the table is missing.
    """
    path = Path(path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - the storage curve is required")
    df = pd.read_csv(path).sort_values("Level_m")
    return (df["Level_m"].to_numpy(dtype="float64"),
            df["Storage_MCM"].to_numpy(dtype="float64"),
            df["Area_km2"].to_numpy(dtype="float64"))


@dataclass
class Reservoir:
    """Storage-elevation curve and daily water balance for Aji IV.

    Level, storage and area all come from the surveyed table in
    data/, interpolated linearly. Storages and areas are therefore
    read rather than modelled; only levels are configured.
    """

    frl_m: float
    min_level_m: float
    dam_top_m: float
    max_safe_level_m: float
    enable_spillway: bool = True
    curve_path: str = str(CURVE_CSV)
    _lv: np.ndarray = field(init=False, repr=False)
    _st: np.ndarray = field(init=False, repr=False)
    _ar: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Load the curve and fit the slopes used above its tabulated range."""
        lv, st, ar = load_curve(self.curve_path)
        self._lv, self._st, self._ar = lv.copy(), st.copy(), ar.copy()
        top = slice(-EXTRAP_FIT_POINTS, None)
        self._top_dsdh = float(np.polyfit(self._lv[top], self._st[top], 1)[0])
        self._top_dadh = float(np.polyfit(self._lv[top], self._ar[top], 1)[0])

    @property
    def dead_storage_mcm(self) -> float:
        """Storage in MCM at the outlet sill, below which nothing is releasable.

        Returns:
            Storage in MCM at min_level_m.
        """
        return self.level_to_storage(self.min_level_m)

    @property
    def gross_storage_mcm(self) -> float:
        """Storage in MCM at full reservoir level.

        Returns:
            Storage in MCM at frl_m.
        """
        return self.level_to_storage(self.frl_m)

    @property
    def surface_area_km2(self) -> float:
        """Water surface area at full reservoir level.

        Returns:
            Area in km2 at frl_m.
        """
        return self.area_at_level(self.frl_m)

    def level_to_storage(self, level: float) -> float:
        """Convert a water level to the storage it holds.

        Args:
            level: water level in m.

        Returns:
            Storage in MCM, extrapolated linearly outside the table.
        """
        if level >= self._lv[-1]:
            return float(self._st[-1] + self._top_dsdh * (level - self._lv[-1]))
        if level <= self._lv[0]:
            return float(max(self._st[0], 0.0))
        return float(np.interp(level, self._lv, self._st))

    def storage_to_level(self, storage: float) -> float:
        """Convert a storage volume to its water level.

        Args:
            storage: storage in MCM.

        Returns:
            Water level in m; the inverse of level_to_storage.
        """
        if storage >= self._st[-1]:
            return float(self._lv[-1] + (storage - self._st[-1]) / self._top_dsdh)
        if storage <= self._st[0]:
            return float(self._lv[0])
        return float(np.interp(storage, self._st, self._lv))

    def area_at_level(self, level: float) -> float:
        """Water surface area at a given level.

        Args:
            level: water level in m.

        Returns:
            Surface area in km2, extrapolated linearly above the table.
        """
        if level >= self._lv[-1]:
            return float(self._ar[-1] + self._top_dadh * (level - self._lv[-1]))
        if level <= self._lv[0]:
            return float(self._ar[0])
        return float(np.interp(level, self._lv, self._ar))

    def surface_area(self, storage: float) -> float:
        """Water surface area for a given storage.

        Args:
            storage: storage in MCM.

        Returns:
            Surface area in km2, read straight off the surveyed table.
        """
        return self.area_at_level(self.storage_to_level(storage))

    def evaporation_mcm(self, storage: float, evap_mm_day: float) -> float:
        """Volume lost to evaporation in one day.

        Args:
            storage: storage in MCM.
            evap_mm_day: evaporation rate in mm/day.

        Returns:
            Evaporated volume in MCM.
        """
        return evap_mm_day * 1e-3 * self.surface_area(storage)

    def releasable_mcm(self, storage: float) -> float:
        """Water that can physically leave through the outlets.

        Args:
            storage: storage in MCM.

        Returns:
            Volume in MCM above the outlet sill; zero at or below dead storage.
        """
        return max(storage - self.dead_storage_mcm, 0.0)

    def step(self, storage: float, inflow_mcm: float, release_mcm: float,
             demand_mcm: float, evap_mm_day: float) -> dict:
        """Advance the water balance by one step.

        Applies inflow, then evaporation, then the controlled release, then
        demand, and finally spill above FRL when the spillway is enabled.

        Args:
            storage: storage in MCM at the start of the step.
            inflow_mcm: inflow in MCM arriving over the step.
            release_mcm: requested controlled release in MCM.
            demand_mcm: downstream demand in MCM to serve after the release.
            evap_mm_day: evaporation in mm over the step; callers with sub-daily
                steps must scale the daily rate first.

        Returns:
            Dict with storage, release_mcm, served_mcm, spill_mcm, evap_mcm and
            curtailed_mcm, all in MCM.
        """
        evap = self.evaporation_mcm(storage, evap_mm_day)
        after_inflow = max(storage + inflow_mcm - evap, 0.0)

        available = self.releasable_mcm(after_inflow)
        release = float(np.clip(release_mcm, 0.0, available))
        served = min(demand_mcm, max(available - release, 0.0))

        new = after_inflow - release - served

        if self.enable_spillway:
            spill = max(new - self.gross_storage_mcm, 0.0)
            new -= spill
        else:
            spill = 0.0
            new = min(new, self.dam_top_storage_mcm)

        return {
            "storage": new,
            "release_mcm": release,
            "served_mcm": served,
            "spill_mcm": spill,
            "evap_mcm": evap,
            "curtailed_mcm": max(release_mcm - release, 0.0),
        }

    @property
    def max_safe_storage_mcm(self) -> float:
        """Storage in MCM at the maximum safe level.

        Returns:
            Storage in MCM at max_safe_level_m.
        """
        return self.level_to_storage(self.max_safe_level_m)

    @property
    def dam_top_storage_mcm(self) -> float:
        """Storage in MCM at the dam crest, where overtopping begins.

        Returns:
            Storage in MCM at dam_top_m.
        """
        return self.level_to_storage(self.dam_top_m)

    @classmethod
    def from_config(cls, dam: dict) -> "Reservoir":
        """Build a Reservoir from the dam section of the config.

        Args:
            dam: the `dam` mapping from config.yaml.

        Returns:
            A Reservoir with the sheet's storages and levels applied.
        """
        return cls(
            frl_m=dam["frl_m"],
            min_level_m=dam["min_level_m"],
            dam_top_m=dam["dam_top_m"],
            max_safe_level_m=dam["max_safe_level_m"],
            enable_spillway=bool(dam.get("enable_spillway", True)),
            curve_path=dam.get("storage_curve_csv", str(CURVE_CSV)),
        )
