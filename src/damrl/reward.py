"""Reward terms, one function each, returned separately for training logs.

The flood term reads a precomputed flood response: downstream flooding is a
function of the floodplain water volume and the release rate
(damrl.flood_surrogate). The env evolves the floodplain volume and passes this
step's *instantaneous* flooded cropland and buildings; this module scales them
into a penalty.
"""

from dataclasses import dataclass

import numpy as np

from damrl.reservoir import MCM_PER_M3S_DAY


@dataclass
class RewardTerms:
    supply: float = 0.0
    demand: float = 0.0
    danger: float = 0.0
    flood: float = 0.0
    catastrophic: float = 0.0

    @property
    def total(self) -> float:
        """Sum of every term.

        Returns:
            The scalar reward passed back to the agent.
        """
        return (self.supply + self.demand + self.danger
                + self.flood + self.catastrophic)

    def as_dict(self) -> dict[str, float]:
        """Flatten the terms for logging.

        Returns:
            Each term by name plus `total`.
        """
        d = {k: float(getattr(self, k)) for k in self.__dataclass_fields__}
        d["total"] = self.total
        return d


class RewardFunction:
    """Assembles the reward terms from config weights."""

    def __init__(self, cfg):
        """Read the weights.

        Args:
            cfg: loaded Config, whose `reward` section holds the weights.
        """
        r = cfg.reward
        self.c1 = r["c1_supply"]
        self.c2 = r["c2_danger"]
        self.k = r["k_danger"]
        self.flood_scale = r["flood_scale"]        # per flooded hectare
        self.building_scale = float(r.get("building_scale", 0.0))  # per building
        self.catastrophic_value = r["catastrophic"]
        self.c4 = r.get("c4_demand", 3.0)
        self.over_penalty = float(cfg.demand.get("over_delivery_penalty", 0.0))
        self.week_len = 7 * int(cfg.env.get("steps_per_day", 1))

    def supply_reward(self, level: float, required_level: float,
                      min_level: float = 0.0) -> float:
        """Credit for sitting at or above the seasonal floor.

        Measured as a fraction of the usable depth between the outlet sill and
        the floor, so an empty reservoir scores zero. A ratio of absolute
        levels would never fall below about 0.7 and would leave most of the
        term as a constant the agent collects regardless of what it does.

        Args:
            level: current water level in m.
            required_level: seasonal minimum level in m.
            min_level: outlet sill in m, the level holding no usable water.

        Returns:
            Reward from zero at the sill to c1_supply at or above the floor.
        """
        span = required_level - min_level
        if span <= 0:
            return self.c1
        frac = (level - min_level) / span
        return self.c1 * float(np.clip(frac, 0.0, 1.0))

    def demand_reward(self, released_week_mcm: float, demand_week_mcm: float,
                      settle: bool) -> float:
        """Credit for meeting the week's downstream volume obligation.

        Releasing beyond the obligation is charged for, so the term rewards
        delivering the right volume rather than merely a large one.

        Args:
            released_week_mcm: volume in MCM released so far this week.
            demand_week_mcm: volume in MCM owed over the week.
            settle: unused, the credit is paid on every step.

        Returns:
            Credit for the week so far divided by the steps in a week. A week
            totals c4_demand only if the obligation is met from its first step.
        """
        if demand_week_mcm <= 0:
            return 0.0
        ratio = released_week_mcm / demand_week_mcm
        met = min(1.0, ratio)
        excess = max(ratio - 1.0, 0.0)
        value = self.c4 * met - self.over_penalty * self.c4 * excess
        return value / self.week_len

    def danger_penalty(self, level: float, max_safe_level: float) -> float:
        """Penalty for exceeding the maximum safe level.

        Args:
            level: current water level in m.
            max_safe_level: level in m above which the dam is beyond design.

        Returns:
            Zero at or below the safe level, growing exponentially above it.
        """
        delta = level - max_safe_level
        if delta <= 0:
            return 0.0
        return -self.c2 * (np.exp(self.k * delta) - 1.0)

    def flood_penalty(self, flooded_cropland_ha: float,
                      buildings_flooded: float = 0.0) -> float:
        """Penalty for the cropland and buildings under water this step.

        The env reads the instantaneous inundated area off the precomputed
        surface area = f(V, Q) (damrl.flood_surrogate); this scales it.

        Args:
            flooded_cropland_ha: cropland under water now, in ha.
            buildings_flooded: buildings under water now.

        Returns:
            Negative reward scaled by the flooded cropland and buildings.
        """
        return -(self.flood_scale * flooded_cropland_ha
                 + self.building_scale * buildings_flooded)

    def __call__(self, *, level: float, required_level: float, max_safe_level: float,
                 flooded_cropland_ha: float, catastrophic: bool, min_level: float = 0.0,
                 buildings_flooded: float = 0.0, released_week_mcm: float = 0.0,
                 demand_week_mcm: float = 0.0, settle: bool = False) -> RewardTerms:
        """Evaluate every term for one step.

        Args:
            level: current water level in m.
            required_level: seasonal minimum level in m.
            max_safe_level: level in m above which the dam is beyond design.
            flooded_cropland_ha: cropland under water this step, in ha.
            catastrophic: True once the level reaches the dam crest.
            min_level: outlet sill in m, used to scale the supply term.
            buildings_flooded: buildings under water this step.
            released_week_mcm: volume in MCM released so far this week.
            demand_week_mcm: volume in MCM owed over the week.
            settle: True on the step the week closes; currently unused.

        Returns:
            RewardTerms holding each term separately.
        """
        return RewardTerms(
            supply=self.supply_reward(level, required_level, min_level),
            demand=self.demand_reward(released_week_mcm, demand_week_mcm, settle),
            danger=self.danger_penalty(level, max_safe_level),
            flood=self.flood_penalty(flooded_cropland_ha, buildings_flooded),
            catastrophic=self.catastrophic_value if catastrophic else 0.0,
        )


def mcm_to_m3s(mcm_per_day: float) -> float:
    """Convert a daily volume to a sustained flow rate.

    Args:
        mcm_per_day: volume in MCM passed over one day.

    Returns:
        Equivalent steady discharge in m3/s.
    """
    return mcm_per_day / MCM_PER_M3S_DAY
