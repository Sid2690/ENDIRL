"""Three sampled years per scenario, on a shared grid.

Rows are scenarios, columns are individual simulated years. Axes are shared, so
reading across a row shows how much years differ within one climate, and
reading down a column shows how much the climates differ. The point is that the
first is usually larger than the second.

    uv run python -m analysis.scenario_grid
    uv run python -m analysis.scenario_grid --years 5 --seed 3
"""

import argparse
import glob

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.seasonal_curves import SCENARIOS, WGEN_OUT
from damrl.config import OUT_DIR

OUT = OUT_DIR / "analysis"
MONTH_STARTS = [1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335]
MONTH_LABELS = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]


def main():
    """Plot daily rainfall for a few sampled years of every scenario.

    Raises:
        SystemExit: if no scenario files are found.
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--years", type=int, default=3, help="sample years per scenario")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    loaded = []
    for tag, label, colour in SCENARIOS:
        files = glob.glob(str(WGEN_OUT / f"synthetic_*y_{tag}_fit*.csv"))
        if files:
            loaded.append((label, colour, pd.read_csv(files[0])))
    if not loaded:
        raise SystemExit("no scenario files found in wgen/output")

    n_rows, n_cols = len(loaded), args.years
    smallest = min(sim["sim_year"].max() for _, _, sim in loaded)
    picks = rng.choice(np.arange(1, smallest + 1), size=n_cols, replace=False)

    ymax = max(
        sim[sim["sim_year"].isin(picks)]["rain_mm"].max() for _, _, sim in loaded
    )

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.4 * n_cols, 1.75 * n_rows),
                             sharex=True, sharey=True)
    axes = np.atleast_2d(axes)
    muted = "#8a8a8a"

    for i, (label, colour, sim) in enumerate(loaded):
        for j, yr in enumerate(picks):
            ax = axes[i, j]
            year = sim[sim["sim_year"] == yr]
            doy = year["doy"].to_numpy()
            rain = year["rain_mm"].to_numpy()
            ax.bar(doy, rain, width=1.0, color=colour, linewidth=0)

            ax.text(0.02, 0.90, f"{rain.sum():,.0f} mm   max {rain.max():.0f}",
                    transform=ax.transAxes, fontsize=8, color=muted, va="top")
            if j == 0:
                ax.set_ylabel(f"{label}\n({sim['sim_year'].nunique()} yr)",
                              fontsize=8.5, rotation=0, ha="right",
                              va="center", labelpad=8)
            if i == 0:
                ax.set_title(f"year {yr}", fontsize=9, color=muted)

            ax.set_xlim(1, 365)
            ax.set_ylim(0, ymax * 1.05)
            ax.set_xticks(MONTH_STARTS)
            ax.set_xticklabels(MONTH_LABELS, fontsize=7)
            ax.tick_params(colors=muted, labelsize=7)
            ax.grid(alpha=0.2, lw=0.5, axis="y")
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)

    fig.suptitle("Individual simulated years — rows are scenarios, columns are draws\n"
                 "shared axes: variation within a row is natural variability, "
                 "down a column is the climate signal",
                 fontsize=11, x=0.02, ha="left")
    fig.supylabel("Daily rainfall (mm)", fontsize=9, color=muted)
    fig.tight_layout(rect=(0.01, 0, 1, 0.96))

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "scenario_grid.png", dpi=150)
    print(f"plot -> {OUT / 'scenario_grid.png'}")

    print(f"\nsampled years: {list(picks)}")
    print(f"{'scenario':<28} " + "  ".join(f"{'yr ' + str(y):>12}" for y in picks))
    for label, _, sim in loaded:
        cells = []
        for yr in picks:
            r = sim[sim["sim_year"] == yr]["rain_mm"]
            cells.append(f"{r.sum():>6,.0f}/{r.max():>5.0f}")
        print(f"{label:<28} " + "  ".join(f"{c:>12}" for c in cells))
    print("\n(annual mm / max daily mm)")


if __name__ == "__main__":
    main()
