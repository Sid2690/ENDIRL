"""Compare the surveyed storage-elevation curve with the sheet and the model.

  uv run python -m analysis.storage_curve
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from damrl.config import DATA_DIR, OUT_DIR, load_config
from damrl.reservoir import Reservoir

CURVE_CSV = DATA_DIR / "Aji-4 Storage-Elevation Curve.csv"


def load_curve() -> pd.DataFrame:
    """Read the surveyed curve.

    Returns:
        Frame with Level_m, Area_km2 and Storage_MCM columns.
    """
    return pd.read_csv(CURVE_CSV).sort_values("Level_m").reset_index(drop=True)


def main():
    """Plot the surveyed curve against the model and the sheet's key levels."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(OUT_DIR / "storage_elevation_curve.png"))
    args = ap.parse_args()

    df = load_curve()
    cfg = load_config()
    r = Reservoir.from_config(cfg.dam)

    hh = np.linspace(r.min_level_m, r.frl_m, 400)
    model_s = np.array([r.level_to_storage(h) for h in hh])
    model_a = np.array([r.surface_area(s) for s in model_s])

    ink, muted, accent = "#1a1a1a", "#8a8a8a", "#2b6cb0"
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))

    ax[0].plot(df.Storage_MCM, df.Level_m, lw=2.4, color=accent,
               label=f"surveyed CSV ({len(df)} pts)")
    ax[0].plot(model_s, hh, "--", lw=1.6, color="#c44e52",
               label="Reservoir in use")
    for lvl, name, col in ((r.frl_m, f"FRL {r.frl_m} m", "#9b2c2c"),
                           (r.min_level_m, f"sill {r.min_level_m} m", muted)):
        ax[0].axhline(lvl, ls=":", lw=1.2, color=col)
        ax[0].text(0.5, lvl + 0.08, name, fontsize=8.5, color=col)
    ax[0].axhspan(df.Level_m.max(), r.frl_m, color="#9b2c2c", alpha=0.07)
    ax[0].text(22, (df.Level_m.max() + r.frl_m) / 2,
               f"CSV ends at {df.Level_m.max():.2f} m,\n{r.frl_m - df.Level_m.max():.2f} m below FRL",
               fontsize=8.5, color="#9b2c2c", ha="center", va="center")
    ax[0].set_xlabel("storage (MCM)")
    ax[0].set_ylabel("reservoir level (m)")
    ax[0].set_title("Storage-elevation curve", fontsize=11)
    ax[0].legend(fontsize=8.5, loc="lower right")
    ax[0].grid(alpha=0.3)

    ax[1].plot(df.Storage_MCM, df.Area_km2, lw=2.4, color="#2ca02c",
               label="surveyed CSV")
    ax[1].plot(model_s, model_a, "--", lw=1.6, color="#c44e52",
               label="Reservoir in use")
    ax[1].axhline(r.surface_area_km2, ls=":", lw=1.2, color="#9b2c2c")
    ax[1].text(0.5, r.surface_area_km2 + 0.15,
               f"{r.surface_area_km2:.2f} km2 at FRL", fontsize=8.5, color="#9b2c2c")
    ax[1].set_xlabel("storage (MCM)")
    ax[1].set_ylabel("surface area (km2)")
    ax[1].set_title("Surface area", fontsize=11)
    ax[1].legend(fontsize=8.5, loc="lower right")
    ax[1].grid(alpha=0.3)

    for a in ax:
        a.tick_params(colors=muted)
        for s in a.spines.values():
            s.set_color("#dddddd")

    fig.suptitle("Surveyed storage-elevation curve, as used by the environment",
                 fontsize=12, color=ink)
    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"plot -> {args.out}")

    print(f"\nCSV     : {df.Level_m.min():.2f}-{df.Level_m.max():.2f} m, "
          f"0-{df.Storage_MCM.max():.2f} MCM, area {df.Area_km2.min():.2f}-{df.Area_km2.max():.2f} km2")
    print(f"in use  : sill {r.min_level_m} m -> dead {r.dead_storage_mcm:.2f} MCM, "
          f"FRL {r.frl_m} m -> gross {r.gross_storage_mcm:.2f} MCM, "
          f"area {r.surface_area_km2:.2f} km2")
    print(f"\nthe table stops at {df.Level_m.max():.2f} m, "
          f"{r.frl_m - df.Level_m.max():.2f} m below FRL; levels above it are "
          "extrapolated from the top of the curve")


if __name__ == "__main__":
    main()
