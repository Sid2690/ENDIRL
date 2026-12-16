"""TensorBoard logging of the physical state, not just reward.

ReservoirLogger averages levels, flows and reward terms over a window of steps,
and tracks per-episode peaks, spill and failure rate over the last 50 episodes.
"""

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

PER_STEP = ("level_m", "storage_mcm", "release_m3s", "inflow_mcm",
            "spill_mcm", "evap_mcm", "curtailed_mcm", "flooded_ha")
TERMS = ("supply", "demand", "danger", "flood", "catastrophic")


class ReservoirLogger(BaseCallback):
    """Log level, flows and each reward term alongside the return.

    Reward alone cannot say whether a policy is holding water, spilling it or
    starving downstream, so the physical quantities are logged next to it.
    """

    def __init__(self, log_freq: int = 1000, verbose: int = 0):
        """Set how often aggregates are written.

        Args:
            log_freq: steps between TensorBoard writes.
            verbose: SB3 verbosity level.
        """
        super().__init__(verbose)
        self.log_freq = log_freq
        self._reset_buffers()
        self.episode_peak_level = []
        self.episode_min_level = []
        self.episode_spill = []
        self.episode_demand_met = []
        self.episode_failures = []
        self.episode_peak_flood = []
        self._ep_levels = []
        self._ep_spill = 0.0
        self._ep_weeks = []
        self._ep_flood = []

    def _reset_buffers(self) -> None:
        """Clear the per-window accumulators."""
        self.buf = {k: [] for k in PER_STEP + TERMS}

    def _on_step(self) -> bool:
        """Accumulate one step and flush aggregates on schedule.

        Returns:
            True, so training continues.
        """
        for info in self.locals.get("infos", []):
            if "level_m" not in info:
                continue
            for k in PER_STEP + TERMS:
                if k in info:
                    self.buf[k].append(float(info[k]))

            self._ep_levels.append(float(info["level_m"]))
            self._ep_spill += float(info.get("spill_mcm", 0.0))
            self._ep_flood.append(float(info.get("flooded_ha", 0.0)))
            if info.get("week_settled"):
                self._ep_weeks.append(float(info.get("week_released_mcm", 0.0)))

            if info.get("episode") is not None or info.get("terminal_observation") is not None:
                if self._ep_levels:
                    self.episode_peak_level.append(max(self._ep_levels))
                    self.episode_min_level.append(min(self._ep_levels))
                self.episode_spill.append(self._ep_spill)
                if self._ep_weeks:
                    self.episode_demand_met.append(float(np.mean(self._ep_weeks)))
                self.episode_failures.append(float(info.get("catastrophic", 0.0) < 0))
                if self._ep_flood:
                    self.episode_peak_flood.append(max(self._ep_flood))
                self._ep_levels, self._ep_spill, self._ep_weeks = [], 0.0, []
                self._ep_flood = []

        if self.n_calls % self.log_freq == 0:
            self._flush()
        return True

    def _flush(self) -> None:
        """Write the accumulated means to TensorBoard and clear them."""
        for k in PER_STEP:
            if self.buf[k]:
                self.logger.record(f"reservoir/{k}", float(np.mean(self.buf[k])))
        for k in TERMS:
            if self.buf[k]:
                self.logger.record(f"reward_terms/{k}", float(np.mean(self.buf[k])))

        if self.buf["level_m"]:
            lv = np.array(self.buf["level_m"])
            self.logger.record("reservoir/level_p05", float(np.percentile(lv, 5)))
            self.logger.record("reservoir/level_p95", float(np.percentile(lv, 95)))

        for name, series in (("peak_level_m", self.episode_peak_level),
                             ("min_level_m", self.episode_min_level),
                             ("spill_mcm", self.episode_spill),
                             ("week_released_mcm", self.episode_demand_met),
                             ("failure_rate", self.episode_failures),
                             ("peak_flooded_ha", self.episode_peak_flood)):
            if series:
                self.logger.record(f"episode/{name}", float(np.mean(series[-50:])))

        self._reset_buffers()
