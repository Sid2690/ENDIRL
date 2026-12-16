"""Gymnasium environment for reservoir operation at Aji IV.

An episode starts on a random day of a randomly drawn year. Its length and step
size come from the env section of config.yaml. End-of-episode storage carries a
terminal value against the seasonal floor, which discourages draining the
reservoir just before the episode ends.

Action  : scalar in [0, 1], the fraction of releasable volume to let out.
Reward  : the terms in damrl.reward, exposed individually through `info`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from gymnasium import Env, spaces

from damrl.config import Config, load_config
from damrl.forecast import WeeklyOutlook
from damrl.gate_selector import GateSelector
from damrl.inflow import build_inflow_series, rainfall_to_inflow
from damrl.scenarios import TRAIN_SCENARIOS, ScenarioLibrary
from damrl.disaggregate import disaggregate_year
from damrl.flood_surrogate import FloodSurface
from damrl.reservoir import MCM_PER_M3S_DAY, Reservoir
from damrl.reward import RewardFunction

MONSOON_START, MONSOON_END = 152, 273     # 1 june to 30 september, as day of year
EVAP_AREA_FRAC = 0.55                     # mean share of full area while drawn down

# (first doy, last doy, fraction of X)
SEASON_FLOORS = [
    (152, 273, 1.00),
    (274, 334, 0.75),
    (335, 59, 0.45),
    (60, 151, 0.15),
]


class DamEnv(Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg: Config | None = None, dam_lat: float = 22.71361,
                 dam_lon: float = 70.48472, synthetic: bool = True,
                 seed: int | None = None, scenarios: list[str] | None = None,
                 split: str = "train"):
        """Build the environment and its observation and action spaces.

        Args:
            cfg: loaded Config; read from config.yaml when None.
            dam_lat: dam latitude in degrees, used for observed rainfall.
            dam_lon: dam longitude in degrees, used for observed rainfall.
            synthetic: draw years from the wgen scenario library when True,
                from the observed ERA5 record when False.
            seed: seed for the environment's own RNG.
            scenarios: scenario names to restrict the library to; the training
                set when None.
            split: which half of each scenario's years to draw from - "train",
                "test", or "all".

        Raises:
            ValueError: if flood.model in the config is not recognised.
        """
        super().__init__()
        self.cfg = cfg or load_config()
        self.reservoir = Reservoir.from_config(self.cfg.dam)
        self.gates = GateSelector.from_config(self.cfg.dam)
        self.reward_fn = RewardFunction(self.cfg)
        # downstream floodplain, per config flood.model:
        #   surface: fills by the release, drains downstream, and floods cropland
        #            as a function of volume and release rate
        #   hgn:     HydroGraphNet rolled out on the floodplain mesh
        self.flood_model = self.cfg.flood.get("model", "surface")
        self.flood_surface = None
        self.flood_gnn = None
        if self.flood_model == "surface":
            self.flood_surface = FloodSurface()
        elif self.flood_model == "hgn":
            from damrl.flood_gnn import FloodGNN

            self.flood_gnn = FloodGNN(self.cfg.flood["hgn"])
        else:
            raise ValueError(f"unknown flood.model {self.flood_model!r}")
        self.terminal_scale = float(self.cfg.reward.get("terminal_storage", 30.0))

        e = self.cfg.env
        self.n_past = int(e["past_rain_windows"])
        self.n_fore = 3      # departure from normal, P(below), P(above)
        self.n_actions = int(e.get("past_action_windows", 7))
        self.steps_per_day = int(e.get("steps_per_day", 1))
        self.week_len = 7 * self.steps_per_day
        self.action_exponent = float(self.cfg.dam.get("action_exponent", 1.0))

        self.episode_days = int(e.get("episode_days", 91))
        self.episode_steps = self.episode_days * self.steps_per_day
        if e.get("episode_hours"):
            # sub-daily episodes, e.g. 54 h to match the HydroGraphNet forecast
            self.episode_steps = max(1, round(float(e["episode_hours"])
                                              * self.steps_per_day / 24.0))
            self.episode_days = self.episode_steps / self.steps_per_day
        self.year_days = 365
        self.year_steps = self.year_days * self.steps_per_day
        self.demand_week = float(self.cfg.demand["demand_mcm_week"])
        self.synthetic = synthetic
        if synthetic:
            self.library = ScenarioLibrary(
                scenarios=scenarios if scenarios is not None else TRAIN_SCENARIOS,
                split=split,
            )
            self.rain_df = None
            climatology = self.library.rain.mean(axis=0)
        else:
            self.library = None
            self.rain_df = build_inflow_series(dam_lat, dam_lon, self.cfg)
            self.observed_years = sorted(self.rain_df["year"].unique())
            doy = self.rain_df["date"].dt.dayofyear.clip(upper=365)
            climatology = (self.rain_df.groupby(doy)["rain_mm"].mean()
                           .reindex(range(1, 366), fill_value=0.0).to_numpy())
        self.outlook = WeeklyOutlook(self.cfg, climatology)

        self.action_space = spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32)

        obs_dim = 1 + self.n_past + self.n_fore + 2 + self.n_actions + 1
        self.observation_space = spaces.Box(
            low=-5.0, high=5.0, shape=(obs_dim,), dtype=np.float32
        )
        self._rng = np.random.default_rng(seed)

    def _sample_year(self) -> tuple[np.ndarray, str]:
        """Draw one year of daily rainfall.

        Returns:
            Tuple of a 365-day rainfall array in mm and its scenario tag.
        """
        if self.synthetic:
            return self.library.sample(self._rng)
        year = self.observed_years[self._rng.integers(len(self.observed_years))]
        rain = self.rain_df.loc[self.rain_df["year"] == year, "rain_mm"].to_numpy()
        if len(rain) < self.year_days:
            rain = np.pad(rain, (0, self.year_days - len(rain)))
        return rain[: self.year_days], f"observed_{year}"

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        """Start a new episode on a random day of a randomly drawn year.

        Args:
            seed: seed for the episode; reseeds the RNG when given.
            options: unused, present for the Gymnasium API.

        Returns:
            Tuple of the first observation and an empty info dict.
        """
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        year_rain, self.scenario = self._sample_year()
        if self.steps_per_day > 1:
            year_rain = disaggregate_year(year_rain, self._rng)
        self.start_step = int(self._rng.integers(0, self.year_steps))
        self.start_doy = self.start_step // self.steps_per_day
        span = self.episode_steps + self.outlook.horizon + 1
        idx = (np.arange(span) + self.start_step) % self.year_steps
        self.rain = year_rain[idx]
        self.inflow = rainfall_to_inflow(
            self.rain,
            mcm_per_mm=self.cfg.inflow["mcm_per_mm"],
            lag_days=self.cfg.inflow["lag_days"],
            baseflow_m3s=self.cfg.inflow["baseflow_m3s"],
            steps_per_day=self.steps_per_day,
        )

        target = self._required_level(0)
        jitter = float(self._rng.uniform(-0.25, 0.25))
        lvl = np.clip(target + jitter * (self.reservoir.frl_m - self.reservoir.min_level_m),
                      self.reservoir.min_level_m, self.reservoir.frl_m)
        self.storage = self.reservoir.level_to_storage(float(lvl))
        self.gates._cursor = 0
        self.t = 0
        self.past_actions: list[float] = []
        self.week_released_mcm = 0.0
        self.demand_week = float(self.cfg.demand["demand_mcm_week"])
        # downstream floodplain state: water volume (Mm3) plus the routing-lag
        # state, since released water takes ~3 h to spread before it floods
        self.floodplain_V = 0.0
        self.floodplain_lag_m3s = 0.0
        if self.flood_gnn is not None:
            # dry floodplain spun up at the scenario's opening flow, passed
            # through the dam as the episode starts
            q0 = float(self.inflow[0]) / (MCM_PER_M3S_DAY / self.steps_per_day)
            r = self.reservoir
            head = r.storage_to_level(self.storage) - r.min_level_m
            self.flood_gnn.reset(q0, self.gates.gates_needed(q0, head, r.frl_m))
        return self._observation(), {}

    def _required_level(self, step: int | None = None) -> float:
        """Minimum level that must be held at this point in the year.

        X is the storage needed to carry demand and evaporation through the dry
        season. It is held flat across the monsoon and steps down through the
        dry season as the next monsoon approaches.

        Args:
            step: step within the episode; the current step when None.

        Returns:
            Seasonal floor level in m.
        """
        step = self.t if step is None else step
        doy = (self.start_step + step) // self.steps_per_day % self.year_days
        r = self.reservoir
        dry_days = self.year_days - (MONSOON_END - MONSOON_START)
        demand_mcm = self.demand_week / 7.0 * dry_days
        evap_mcm = (self.cfg.inflow["evap_mm_day"] * 1e-3 * r.surface_area_km2
                    * EVAP_AREA_FRAC * dry_days)
        x_storage = min(r.dead_storage_mcm + demand_mcm + evap_mcm,
                        r.level_to_storage(r.frl_m))
        for start, end, frac in SEASON_FLOORS:
            inside = (start <= doy <= end) if start <= end else (doy >= start or doy <= end)
            if inside:
                storage = r.dead_storage_mcm + frac * (x_storage - r.dead_storage_mcm)
                return r.storage_to_level(storage)
        return r.min_level_m

    def _observation(self) -> np.ndarray:
        """Assemble the observation vector.

        Returns:
            Array of level, past rainfall, weekly outlook, cyclic date, recent
            actions and the fraction of this week's demand still owed.
        """
        r = self.reservoir
        level = r.storage_to_level(self.storage)
        level_n = (level - r.min_level_m) / max(r.frl_m - r.min_level_m, 1e-9)

        # past rain stays a daily window whatever the step size, so the agent
        # sees the same span of weather at any resolution
        spd = self.steps_per_day
        past = np.zeros(self.n_past)
        for i in range(self.n_past):
            hi = self.t - i * spd
            lo = max(hi - spd, 0)
            if hi > 0:
                past[i] = float(self.rain[lo:hi].sum())

        doy = (self.start_step + self.t) // spd % 365
        h = self.outlook.horizon * spd
        week = float(self.rain[self.t : self.t + h].sum())
        fore = self.outlook.observation(week, doy, self._rng)

        angle = 2 * np.pi * doy / 365

        acts = np.zeros(self.n_actions)
        for i, a in enumerate(reversed(self.past_actions[-self.n_actions:])):
            acts[i] = a

        owed = 1.0 - min(self.week_released_mcm / max(self.demand_week, 1e-9), 1.0)

        obs = np.concatenate([
            [level_n],
            past / 50.0,                     # rainfall rarely exceeds ~50 mm/day
            fore,                            # departure from normal + terciles
            [np.sin(angle), np.cos(angle)],  # cyclic date: keeps year end next to year start
            acts,
            [owed],
        ])
        return np.clip(obs, -5.0, 5.0).astype(np.float32)

    def step(self, action):
        """Advance one step, of 24 / steps_per_day hours.

        Args:
            action: array-like whose first element is the release fraction
                in [0, 1], raised to action_exponent before scaling.

        Returns:
            Tuple of observation, reward, terminated, truncated and info, where
            info carries each reward term and every flow in MCM.
        """
        r = self.reservoir
        frac = float(np.clip(np.asarray(action).ravel()[0], 0.0, 1.0))

        level = r.storage_to_level(self.storage)
        head = level - r.min_level_m
        max_m3s = self.gates.max_release_m3s(head, r.frl_m)
        available_mcm = max(self.storage - r.dead_storage_mcm, 0.0)

        mcm_per_m3s_step = MCM_PER_M3S_DAY / self.steps_per_day
        scaled = frac ** self.action_exponent
        release_mcm = min(scaled * max_m3s * mcm_per_m3s_step, available_mcm)
        release_m3s = release_mcm / mcm_per_m3s_step

        bal = r.step(
            self.storage,
            inflow_mcm=float(self.inflow[self.t]),
            release_mcm=release_mcm,
            demand_mcm=0.0,   # irrigation is settled weekly, not per step
            evap_mm_day=self.cfg.inflow["evap_mm_day"] / self.steps_per_day,
        )
        self.storage = bal["storage"]
        release_mcm = bal["release_mcm"]
        spill_mcm = bal["spill_mcm"]
        total_out_mcm = release_mcm + spill_mcm
        total_out_m3s = total_out_mcm / mcm_per_m3s_step

        # evolve the downstream floodplain: fill by this release, shed by
        # drainage, then read the inundated cropland from the 2D response
        # surface -- which depends on both the volume and the release rate, so
        # dumping water (high rate) floods more than spreading it does
        hours = 24.0 / self.steps_per_day
        if self.flood_gnn is not None:
            n_open = self.gates.gates_needed(total_out_m3s, head, r.frl_m)
            damage = self.flood_gnn.step(total_out_m3s, hours, n_open)
            self.floodplain_V = damage["floodplain_V_Mm3"]
        else:
            self.floodplain_V, self.floodplain_lag_m3s = self.flood_surface.step(
                self.floodplain_V, self.floodplain_lag_m3s, total_out_m3s, hours=hours)
            damage = self.flood_surface.evaluate(self.floodplain_V, total_out_m3s)

        self.past_actions.append(frac)
        self.week_released_mcm += release_mcm

        settle = (self.t + 1) % self.week_len == 0

        new_level = r.storage_to_level(self.storage)
        catastrophic = new_level >= r.dam_top_m

        terms = self.reward_fn(
            level=new_level,
            required_level=self._required_level(),
            max_safe_level=r.max_safe_level_m,
            min_level=r.min_level_m,
            flooded_cropland_ha=damage["flooded_cropland_ha"],
            buildings_flooded=damage["buildings_flooded"],
            catastrophic=catastrophic,
            released_week_mcm=self.week_released_mcm,
            demand_week_mcm=self.demand_week,
            settle=settle,
        )

        info_week = self.week_released_mcm
        if settle:
            self.week_released_mcm = 0.0
        self.t += 1
        terminated = bool(catastrophic)
        truncated = self.t >= self.episode_steps

        if truncated and not terminated:
            tgt = self._required_level(self.episode_steps)
            deficit = max(tgt - new_level, 0.0) / max(r.frl_m - r.min_level_m, 1e-9)
            terms.supply += self.terminal_scale * (1.0 - deficit)

        info = terms.as_dict()
        info.update({
            "scenario": self.scenario,
            "start_doy": self.start_doy,
            "level_m": new_level,
            "storage_mcm": self.storage,
            "release_m3s": total_out_m3s,
            "spill_mcm": spill_mcm,
            "evap_mcm": bal["evap_mcm"],
            "curtailed_mcm": bal["curtailed_mcm"],
            "flooded_ha": damage["flooded_cropland_ha"],     # instantaneous, this step
            "buildings_flooded": damage["buildings_flooded"],
            "floodplain_V_Mm3": self.floodplain_V,
            "max_depth_m": damage.get("max_depth_m", float("nan")),
            "flood_model": damage.get("hgn_model", self.flood_model),
            "week_released_mcm": info_week,
            "week_settled": settle,
            "inflow_mcm": float(self.inflow[self.t - 1]),
            "gates": self.gates.select(release_m3s, head, r.frl_m),
        })
        obs = self._observation() if not terminated else np.zeros(
            self.observation_space.shape, dtype=np.float32
        )
        return obs, float(terms.total), terminated, truncated, info


def make_env(**kwargs) -> DamEnv:
    """Factory for vectorised training runs.

    Args:
        **kwargs: forwarded to DamEnv.

    Returns:
        A new DamEnv.
    """
    return DamEnv(**kwargs)
