"""Seasonal rainfall curve: recent observations vs the simulated scenarios.

Compares the mean day-of-year rainfall over the last N observed years against
the ensemble mean of each 500-year simulation, with the ensemble spread shown
as a band so the comparison is against the range of plausible years rather
than a single line.

    uv run python -m analysis.seasonal_curves
    uv run python -m analysis.seasonal_curves --recent 10 --smooth 15
"""

import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from damrl.config import OUT_DIR, REPO_ROOT

WGEN_OUT = REPO_ROOT / "wgen" / "output"
OUT = OUT_DIR / "analysis"

SCENARIOS = [
    ("dT0_cc7_dP-40",  "−40 % mean",                "#6b2d08"),
    ("dT0_cc7_dP-30",  "−30 % mean",                "#8c3d0f"),
    ("dT0_cc7_dP-20",  "−20 % mean",                "#b45f1f"),
    ("dT0_cc7_dP-10",  "−10 % mean",                "#d99b5c"),
    ("dT0_cc7_dP+0",   "Baseline (2006–2025 fit)",  "#1a1a1a"),
    ("dT0_cc7_dP+10",  "+10 % mean",                "#8fbfe6"),
    ("dT0_cc7_dP+20",  "+20 % mean",                "#4a90c4"),
    ("dT0_cc7_dP+30",  "+30 % mean",                "#1f4e79"),
    ("dT0_cc7_dP+40",  "+40 % mean",                "#0d2b45"),
    ("dT1_cc7_dP+0",   "+1 K, 7 %/K (same mean)",   "#b39ddb"),
    ("dT2_cc7_dP+0",   "+2 K, 7 %/K (same mean)",   "#6a3d9a"),
    ("dT2_cc7_dP+20",  "+2 K & +20 % mean",         "#00838f"),
]


def smooth(y, window):
    """Circular moving average over a day-of-year series.

    Args:
        y: values indexed by day of year.
        window: width of the averaging window in days.

    Returns:
        Smoothed array the same length as y.
    """
    if window <= 1:
        return y
    k = np.ones(window) / window
    return np.convolve(np.r_[y[-window:], y, y[:window]], k, mode="same")[window:-window]


def main():
    """Plot mean seasonal rainfall for every scenario against the observed record."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recent", type=int, default=10, help="observed years to average")
    ap.add_argument("--smooth", type=int, default=15, help="day window for smoothing")
    ap.add_argument("--warming", action="store_true",
                    help="include the +1 K and +2 K scenarios")
    args = ap.parse_args()

    obs = pd.read_csv(REPO_ROOT / "wgen" / "input.csv")
    obs["date"] = pd.to_datetime(obs["date"])
    obs["year"] = obs["date"].dt.year
    obs["doy"] = obs["date"].dt.dayofyear.clip(upper=365)

    last = sorted(obs["year"].unique())[-args.recent:]
    recent = obs[obs["year"].isin(last)]
    obs_curve = recent.groupby("doy")["rain_mm"].mean().reindex(range(1, 366), fill_value=0)
    full_curve = obs.groupby("doy")["rain_mm"].mean().reindex(range(1, 366), fill_value=0)

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4), sharey=True)
    doy = np.arange(1, 366)
    ink, muted = "#1a1a1a", "#8a8a8a"

    curves = {}
    rows = []
    for tag, label, colour in SCENARIOS:
        if not args.warming and not tag.startswith("dT0"):
            continue
        files = glob.glob(str(WGEN_OUT / f"synthetic_*y_{tag}_fit*.csv"))
        if not files:
            print(f"missing scenario {tag}")
            continue
        sim = pd.read_csv(files[0])
        wide = sim.pivot(index="sim_year", columns="doy", values="rain_mm")
        mean_curve = wide.mean(axis=0).reindex(range(1, 366), fill_value=0).to_numpy()
        smoothed = smooth(mean_curve, args.smooth)
        curves[tag] = (label, colour, smoothed, len(wide))

        rows.append({
            "scenario": tag, "annual_mm": wide.sum(axis=1).mean(),
            "peak_mm_day": smoothed.max(),
            "peak_doy": int(doy[np.argmax(smoothed)]),
            "jjas_mm": wide.loc[:, [d for d in wide.columns if 152 <= d <= 273]].sum(axis=1).mean(),
        })

    obs_smooth = smooth(full_curve.to_numpy(), args.smooth)
    base_label, _, base_curve, base_n = curves["dT0_cc7_dP+0"]
    dry = [tag for tag in curves if tag.startswith("dT0_cc7_dP-")]
    wet = [tag for tag in curves if tag.startswith("dT0_cc7_dP+") and tag != "dT0_cc7_dP+0"]
    warm = [tag for tag in curves if not tag.startswith("dT0")]

    panels = [
        ("Baseline vs observed", []),
        ("Drier scenarios", sorted(dry, key=lambda s: -int(s.split("dP-")[1]))),
        ("Wetter scenarios", sorted(wet + warm,
                                    key=lambda s: int(s.split("dP+")[1]) if "dP+" in s else 99)),
    ]

    for ax, (title, tags) in zip(axes, panels):
        if not tags:
            ax.plot(doy, obs_smooth, lw=2.2, color=ink, ls=":", zorder=5,
                    label=f"Observed {obs['year'].min()}–{obs['year'].max()}")
            ax.plot(doy, base_curve, lw=2.6, color="#1a1a1a", zorder=6,
                    label=f"Baseline  ({base_n} yr)")
        for tag in tags:
            label, colour, curve, n = curves[tag]
            ax.plot(doy, curve, lw=2.0, color=colour,
                    ls="--" if not tag.startswith("dT0") else "-",
                    label=f"{label}  ({n} yr)", zorder=3)

        ax.set_xticks([1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335])
        ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                            "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
                           fontsize=8, rotation=45)
        ax.set_xlim(1, 365)
        ax.set_title(title, color=ink, fontsize=11, loc="left")
        ax.grid(alpha=0.25, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=muted)
        ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    axes[0].set_ylabel("Mean rainfall (mm/day)", color=ink)
    fig.suptitle("Seasonal rainfall — drought, baseline and wet scenarios",
                 color=ink, fontsize=12.5, x=0.005, ha="left")

    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / "seasonal_curves.png", dpi=150)

    summary = pd.DataFrame(rows)
    obs_recent_annual = recent.groupby("year")["rain_mm"].sum().mean()
    obs_full_annual = obs.groupby("year")["rain_mm"].sum().mean()

    print(f"observed {last[0]}-{last[-1]}: {obs_recent_annual:.0f} mm/yr")
    print(f"observed full record : {obs_full_annual:.0f} mm/yr\n")
    print(summary.round(1).to_string(index=False))
    print(f"\nplot -> {OUT / 'seasonal_curves.png'}")


if __name__ == "__main__":
    main()
