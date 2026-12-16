"""Dynamic flood surrogate: a floodplain that fills, drains, and floods by rate.

Reads a precomputed response surface (data/flood_surface.npz) -- plain numpy
arrays, no hydraulic model is needed at runtime. The surface was fitted offline
from 2D flood simulations (that tooling is archived in dump/, not part of this
project). It is a small dynamic model carrying the effects the 2D solve showed:

  * drain(V)   the floodplain drains downstream at a rate that rises with its
               water volume, so a release that is spread out never piles up.
  * area(V,Q)  inundated cropland (and buildings) depends on both the water
               volume V AND the release rate Q -- at the same volume, faster
               flow floods more (momentum / terrain crossing).

The RL env keeps one state, the floodplain volume V, and each hour:
    V <- max(0, V + (release - drain(V)) * dt)
    flood damage = area(V, release)          # instantaneous, ha and buildings

So dumping water spikes V (and the flooded area); spreading it lets drain(V)
keep V -- and the flood -- low. That is the operational lever a static curve
could not express.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

DEFAULT_SURFACE = Path(__file__).resolve().parents[2] / "data" / "flood_surface.npz"

MCM_PER_M3 = 1e-6
SECONDS_PER_HOUR = 3600.0


class FloodSurface:
    """Floodplain fill/drain dynamics + the area = f(V, Q) response surface."""

    #: hours for released water to travel and spread onto the floodplain, fitted
    #: against the 2D simulations at the env's hourly step (tau=3 h cuts
    #: agent-regime area error from ~52% to ~12%)
    DEFAULT_ROUTING_LAG_H = 3.0

    def __init__(self, surface_npz: Path | str = DEFAULT_SURFACE,
                 routing_lag_h: float | None = None):
        """Load the sampled surface and drain law.

        Args:
            surface_npz: the precomputed response-surface ``.npz``.
            routing_lag_h: travel/spreading lag in hours; the fitted default
                when None.

        Raises:
            FileNotFoundError: if the surface has not been built yet.
        """
        self.routing_lag_h = (self.DEFAULT_ROUTING_LAG_H
                              if routing_lag_h is None else float(routing_lag_h))
        surface_npz = Path(surface_npz)
        if not surface_npz.is_file():
            raise FileNotFoundError(
                f"{surface_npz} not found - the precomputed flood response "
                "surface ships in damRL/data/"
            )
        d = np.load(surface_npz, allow_pickle=False)
        self.v_grid = d["v_grid"]                 # Mm3, linear
        self.q_grid = d["q_grid"]                 # m3/s, geometric
        self.area_grid = d["area_grid"]           # ha,  [nV, nQ]
        self.buildings_grid = d["buildings_grid"]
        self.drain_V = d["drain_V"]               # Mm3
        self.drain_Q = d["drain_Q"]               # m3/s
        self._logq = np.log10(self.q_grid)
        self._vidx = np.arange(len(self.v_grid))
        self._qidx = np.arange(len(self.q_grid))
        self.max_volume_Mm3 = float(self.v_grid[-1])

    # -- floodplain outflow (drainage) -------------------------------------

    def drain(self, volume_Mm3: float) -> float:
        """Downstream through-flow (m3/s) the floodplain sheds at this volume.

        Args:
            volume_Mm3: floodplain water volume in million m3.

        Returns:
            Drainage rate in m3/s (clamped at the sampled maximum above range).
        """
        return float(np.interp(volume_Mm3, self.drain_V, self.drain_Q))

    def step_volume(self, volume_Mm3: float, release_m3s: float,
                    hours: float = 1.0) -> float:
        """Advance the floodplain volume one step: fill by inflow, shed by drain.

        Args:
            volume_Mm3: current floodplain volume in million m3.
            release_m3s: rate arriving on the floodplain over the step, m3/s.
            hours: step length in hours.

        Returns:
            The new floodplain volume in million m3 (never negative).
        """
        net_m3s = release_m3s - self.drain(volume_Mm3)
        dV = net_m3s * SECONDS_PER_HOUR * hours * MCM_PER_M3
        return max(0.0, volume_Mm3 + dV)

    def step(self, volume_Mm3: float, lagged_release_m3s: float,
             release_m3s: float, hours: float = 1.0) -> tuple[float, float]:
        """Advance the floodplain state one step, with routing memory.

        Water released does not land on the floodplain instantly -- it takes a
        few hours to travel and spread. Routing the release through a first-order
        lag before it fills the store reproduces that, and it is what the release
        history enters through (fitted tau ~3 h; without it the agent-regime
        error is ~4x worse).

        Args:
            volume_Mm3: current floodplain volume in million m3.
            lagged_release_m3s: the lag state carried from the previous step.
            release_m3s: release commanded over this step, m3/s.
            hours: step length in hours.

        Returns:
            Tuple of the new floodplain volume and the new lag state.
        """
        if self.routing_lag_h > 0:
            alpha = min(hours / self.routing_lag_h, 1.0)
            lagged = lagged_release_m3s + (release_m3s - lagged_release_m3s) * alpha
        else:
            lagged = release_m3s
        return self.step_volume(volume_Mm3, lagged, hours=hours), lagged

    # -- inundation given volume and rate ----------------------------------

    def _bilinear(self, volume_Mm3: float, release_m3s: float,
                  grid: np.ndarray) -> float:
        """Look up a grid by bilinear interpolation on (V, log Q).

        Args:
            volume_Mm3: floodplain water volume in million m3.
            release_m3s: release rate in m3/s.
            grid: values indexed [volume, rate].

        Returns:
            Interpolated value; inputs outside the grid are clamped to its edge.
        """
        v = min(max(volume_Mm3, self.v_grid[0]), self.v_grid[-1])
        q = min(max(release_m3s, self.q_grid[0]), self.q_grid[-1])
        vi = float(np.interp(v, self.v_grid, self._vidx))
        qi = float(np.interp(np.log10(q), self._logq, self._qidx))
        v0, q0 = int(np.floor(vi)), int(np.floor(qi))
        v1 = min(v0 + 1, len(self.v_grid) - 1)
        q1 = min(q0 + 1, len(self.q_grid) - 1)
        fv, fq = vi - v0, qi - q0
        return float(
            grid[v0, q0] * (1 - fv) * (1 - fq) + grid[v1, q0] * fv * (1 - fq)
            + grid[v0, q1] * (1 - fv) * fq + grid[v1, q1] * fv * fq
        )

    def evaluate(self, volume_Mm3: float, release_m3s: float) -> dict:
        """Inundated cropland and buildings for a floodplain state and rate.

        Args:
            volume_Mm3: floodplain water volume in million m3.
            release_m3s: current release rate in m3/s.

        Returns:
            Dict with flooded cropland (ha) and buildings, both instantaneous.
        """
        return {
            "flooded_cropland_ha": self._bilinear(volume_Mm3, release_m3s, self.area_grid),
            "buildings_flooded": self._bilinear(volume_Mm3, release_m3s, self.buildings_grid),
        }
