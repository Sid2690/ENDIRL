"""Non-learned operating policies that bracket the agent's performance.

Each policy is called as policy(obs, env) and returns an action, like a trained
agent. ConstantRelease is the naive floor, RuleCurve is standard practice, and
PerfectForesight cheats by reading future inflow. BASELINES maps names to classes.
"""

import numpy as np

from damrl.reservoir import MCM_PER_M3S_DAY


class ConstantRelease:
    """Take the same action on every step."""

    def __init__(self, frac: float = 0.15):
        """Fix the release fraction.

        Args:
            frac: constant action in [0, 1].
        """
        self.frac = frac

    def __call__(self, obs, env=None) -> np.ndarray:
        """Return the fixed action.

        Args:
            obs: unused, present for the policy interface.
            env: unused, present for the policy interface.

        Returns:
            Single-element action array.
        """
        return np.array([self.frac], dtype=np.float32)


class RuleCurve:
    """Classic reservoir rule: release above the seasonal floor, hold below."""

    def __init__(self, gain: float = 3.0, floor: float = 0.02):
        """Set the proportional response.

        Args:
            gain: action per unit of normalised level above the floor.
            floor: minimum action, released even when below the floor.
        """
        self.gain = gain
        self.floor = floor

    def __call__(self, obs, env) -> np.ndarray:
        """Choose a release from the gap to the seasonal floor.

        Args:
            obs: unused, the policy reads state from env directly.
            env: the DamEnv being driven.

        Returns:
            Single-element action array in [0, 1].
        """
        r = env.reservoir
        level = r.storage_to_level(env.storage)
        target = env._required_level()
        excess = (level - target) / max(r.frl_m - r.min_level_m, 1e-9)
        return np.array([np.clip(self.floor + self.gain * excess, 0.0, 1.0)],
                        dtype=np.float32)


class PerfectForesight:
    """Greedy bound that pre-releases against known upcoming inflow.

    Not a true optimum; an LP would be tighter.
    """

    def __init__(self, horizon: int = 10):
        """Set how far ahead the policy looks.

        Args:
            horizon: steps of future inflow to read.
        """
        self.horizon = horizon

    def __call__(self, obs, env) -> np.ndarray:
        """Release enough to absorb inflow that would exceed headroom.

        Args:
            obs: unused, the policy reads state from env directly.
            env: the DamEnv being driven.

        Returns:
            Single-element action array in [0, 1].
        """
        r = env.reservoir
        t = env.t
        ahead = env.inflow[t : t + self.horizon]
        if len(ahead) == 0:
            return np.array([0.0], dtype=np.float32)

        headroom = max(r.level_to_storage(r.frl_m) - env.storage, 0.0)
        need = max(float(ahead.sum()) - headroom, 0.0) / max(self.horizon, 1)

        level = r.storage_to_level(env.storage)
        head = level - r.min_level_m
        max_mcm = env.gates.max_release_m3s(head, r.frl_m) * MCM_PER_M3S_DAY
        return np.array([np.clip(need / max(max_mcm, 1e-9), 0.0, 1.0)],
                        dtype=np.float32)


BASELINES = {
    "constant": ConstantRelease,
    "rule_curve": RuleCurve,
    "foresight": PerfectForesight,
}
