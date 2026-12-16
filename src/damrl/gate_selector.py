"""Deterministic rule-based gate selector.

The policy decides *how much* water to release; this decides *which gates* pass
it. Keeping the split means:

  - gate wear stays uniform, because selection rotates rather than being
    whatever the policy happened to latch onto
  - gates can be flagged unavailable for maintenance without retraining
  - hydro-power gates get priority, so generation is not left on the table
  - per-gate outflow can be controlled exactly as a function of head

There is no learning here, and that is the point: the only state is the rotation
cursor, so it can be unit-tested and swapped without touching the agent.
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class GateSelector:
    n_gates: int = 8
    capacity_m3s: float = 150.0        # per gate, at FRL (full reservoir level)
    sill_m: float = 0.0                # outlet sill; head at FRL = frl - sill
    hydro_gates: tuple[int, ...] = (0, 1)
    min_open_frac: float = 0.05        # below this a gate stays shut
    _cursor: int = field(default=0, repr=False)

    def gate_capacity(self, head_m: float, frl_m: float) -> float:
        """Discharge through one fully open gate.

        `capacity_m3s` is the per-gate discharge at full reservoir level, where
        the head above the outlet sill is (frl - sill). Discharge scales with the
        square root of head as the pool draws down. Rated so all gates open at
        FRL give the salient-features design discharge (Aji-IV: 57 x 322 =
        18,354 m3/s at 20.40 m).

        Args:
            head_m: head above the outlet sill in m.
            frl_m: full reservoir level in m.

        Returns:
            Discharge in m3/s.
        """
        head = max(head_m, 0.0)
        ref_head = max(frl_m - self.sill_m, 1e-9)      # head at FRL
        return self.capacity_m3s * np.sqrt(head / ref_head)

    def select(self, release_m3s: float, head_m: float, frl_m: float,
               unavailable: set[int] | None = None) -> dict[int, float]:
        """Split a target discharge into per-gate opening fractions.

        Hydro gates fill first, then the remainder spreads over the other
        eligible gates from a rotating cursor.

        Args:
            release_m3s: target total discharge in m3/s.
            head_m: head above the outlet sill in m.
            frl_m: full reservoir level in m.
            unavailable: gate indices that cannot be opened.

        Returns:
            Opening fraction in [0, 1] by gate index; gates below
            min_open_frac are omitted.
        """
        unavailable = unavailable or set()
        cap = self.gate_capacity(head_m, frl_m)
        if cap <= 0 or release_m3s <= 0:
            return {}

        eligible = [g for g in range(self.n_gates) if g not in unavailable]
        if not eligible:
            return {}

        hydro = [g for g in eligible if g in self.hydro_gates]
        spill = [g for g in eligible if g not in self.hydro_gates]
        order = hydro + [spill[(self._cursor + i) % len(spill)] for i in range(len(spill))] \
            if spill else hydro

        remaining = release_m3s
        openings: dict[int, float] = {}
        for gate in order:
            if remaining <= 0:
                break
            take = min(remaining, cap)
            frac = take / cap
            if frac >= self.min_open_frac:
                openings[gate] = round(float(frac), 4)
                remaining -= take

        if spill:
            self._cursor = (self._cursor + 1) % len(spill)
        return openings

    def gates_needed(self, release_m3s: float, head_m: float, frl_m: float) -> int:
        """Fully open gates needed to pass a discharge at this head.

        Args:
            release_m3s: total discharge in m3/s.
            head_m: head above the outlet sill in m.
            frl_m: full reservoir level in m.

        Returns:
            Number of gates, capped at n_gates.
        """
        cap = self.gate_capacity(head_m, frl_m)
        if release_m3s <= 0 or cap <= 0:
            return 0
        return min(int(np.ceil(release_m3s / cap - 1e-9)), self.n_gates)

    def max_release_m3s(self, head_m: float, frl_m: float,
                        unavailable: set[int] | None = None) -> float:
        """Discharge with every available gate fully open.

        Args:
            head_m: head above the outlet sill in m.
            frl_m: full reservoir level in m.
            unavailable: gate indices that cannot be opened.

        Returns:
            Maximum discharge in m3/s.
        """
        unavailable = unavailable or set()
        n = self.n_gates - len(unavailable)
        return max(n, 0) * self.gate_capacity(head_m, frl_m)

    @classmethod
    def from_config(cls, dam: dict) -> "GateSelector":
        """Build a GateSelector from the dam section of the config.

        Args:
            dam: the `dam` mapping from config.yaml.

        Returns:
            A GateSelector with the sheet's gate count and rating.
        """
        return cls(
            n_gates=dam["n_gates"],
            capacity_m3s=dam["gate_capacity_m3s"],
            sill_m=dam.get("min_level_m", 0.0),
            hydro_gates=tuple(dam.get("hydro_gates", ())),
        )
