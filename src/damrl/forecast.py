"""IMD-style weekly rainfall outlook.

IMD's extended range product does not give millimetres. It gives the coming
week relative to *normal* — a percentage departure, and probabilities that the
week falls in the below / near / above tercile. This reproduces that, including
the fact that the forecast is wrong most of the time.

Normal is the day-of-year climatological mean of the 7-day rainfall total,
computed from the observed record. That is the long-period-average convention
IMD uses, so "120 % of normal" means the same thing here as in a bulletin.

Skill is modelled by shrinking the true anomaly toward climatology:

    forecast_anomaly = rho * true_anomaly * (1 + noise) + (1 - rho) * 0

At rho = 1 the forecast is perfect; at rho = 0 it always says "normal", which
is what a forecast with no skill should say. Real extended-range skill sits
around 0.4-0.5 for week one.
"""

import numpy as np


class WeeklyOutlook:
    """Turns true future rainfall into an IMD-style probabilistic outlook."""

    def __init__(self, cfg, climatology: np.ndarray):
        """Precompute the normal rainfall total for every day of year.

        Args:
            cfg: loaded Config, whose `forecast` section holds the skill,
                noise and tercile settings.
            climatology: mean daily rainfall in mm, indexed by day of year.
        """
        f = cfg.forecast
        self.horizon = int(f["horizon_days"])
        self.rho = float(f["skill_correlation"])
        self.noise = float(f["noise_frac"])
        self.sharpness = float(f["prob_sharpness"])
        self.lo, self.hi = (float(x) for x in f["tercile_edges"])
        self.normal = np.array([
            climatology[np.arange(d, d + self.horizon) % 365].sum()
            for d in range(365)
        ])
        self.normal = np.maximum(self.normal, 1e-3)

    def __call__(self, true_week_mm: float, doy: int,
                 rng: np.random.Generator) -> dict:
        """Turn a true weekly total into a probabilistic outlook.

        The anomaly is shrunk toward normal by the skill correlation and then
        perturbed, so a dry week is never forecast with certainty.

        Args:
            true_week_mm: true rainfall in mm over the coming horizon.
            doy: day of year the forecast is issued on.
            rng: generator supplying the forecast error.

        Returns:
            Dict with normal_mm, pct_of_normal and the three tercile
            probabilities p_below, p_near and p_above.
        """
        normal = float(self.normal[doy % 365])
        true_ratio = true_week_mm / normal

        anom = (true_ratio - 1.0) * self.rho
        anom *= 1.0 + self.noise * rng.normal()
        ratio = max(1.0 + anom, 0.0)

        centres = np.array([0.5 * self.lo, 0.5 * (self.lo + self.hi), 1.5 * self.hi])
        logits = -self.sharpness * np.abs(np.log((centres + 1e-6) / (ratio + 1e-6)))
        p = np.exp(logits - logits.max())
        p /= p.sum()

        return {
            "normal_mm": normal,
            "pct_of_normal": 100.0 * ratio,
            "p_below": float(p[0]),
            "p_near": float(p[1]),
            "p_above": float(p[2]),
        }

    def observation(self, true_week_mm: float, doy: int,
                    rng: np.random.Generator) -> np.ndarray:
        """Pack the outlook into the agent's observation slots.

        p_near is dropped; the terciles sum to one.

        Args:
            true_week_mm: true rainfall in mm over the coming horizon.
            doy: day of year the forecast is issued on.
            rng: generator supplying the forecast error.

        Returns:
            Array of departure from normal centred on zero, P(below) and
            P(above).
        """
        o = self(true_week_mm, doy, rng)
        return np.array([
            np.clip(o["pct_of_normal"] / 100.0, 0.0, 4.0) - 1.0,   # centred on normal
            o["p_below"], o["p_above"],
        ])
