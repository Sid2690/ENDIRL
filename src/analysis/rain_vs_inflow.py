"""Rainfall against inflow, paired by hour rather than plotted over time.

Compares ERA5 hourly rainfall at the dam with the modelled 20-year inflow
hydrograph, to calibrate the rainfall-to-inflow coefficient and to measure the
catchment's response time instead of assuming it.

    uv run python -m analysis.rain_vs_inflow
    uv run python -m analysis.rain_vs_inflow --window 24
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from damrl.config import DATA_DIR, OUT_DIR, load_config
from damrl.reservoir import MCM_PER_M3S_DAY

HYDROGRAPH = DATA_DIR / "aji4_20yr_hourly_inflow_hydrograph.csv"
ERA5 = DATA_DIR / "era5_hourly_aji_iv.csv"
LAGS_H = [0, 1, 2, 3, 4, 6, 8, 12, 18, 24, 36, 48, 72]
WINDOWS_H = [1, 3, 6, 12, 24, 48, 72, 120, 168]


def load_pair() -> pd.DataFrame:
    """Pair hourly rainfall with hourly inflow over the overlapping period.

    Returns:
        Frame with datetime, rain_mm and inflow_m3s columns.

    Raises:
        FileNotFoundError: if either input is missing.
    """
    for path in (HYDROGRAPH, ERA5):
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found - run:  uv run python scripts/fetch_era5.py --hourly"
            )
    e = pd.read_csv(ERA5, parse_dates=["datetime"])[["datetime", "precipitation"]]
    h = pd.read_csv(HYDROGRAPH, parse_dates=["datetime"])
    df = e.merge(h, on="datetime", how="inner")
    return df.rename(columns={"precipitation": "rain_mm",
                              "modelled_inflow_m3s": "inflow_m3s"})


def main():
    """Plot the hourly rainfall-inflow relationship and the response time."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--window", type=int, default=24,
                    help="hours of rainfall accumulated against each inflow hour")
    ap.add_argument("--degree", type=int, default=2,
                    help="polynomial degree fitted to the hourly pairs")
    ap.add_argument("--out", default=str(OUT_DIR / "analysis" / "rain_vs_inflow.png"))
    args = ap.parse_args()

    df = load_pair()
    rain, flow = df["rain_mm"].to_numpy(), df["inflow_m3s"].to_numpy()

    lag_corr = [np.corrcoef(rain[: len(rain) - k], flow[k:])[0, 1] for k in LAGS_H]
    win_corr = [df["rain_mm"].rolling(w, min_periods=1).sum().corr(df["inflow_m3s"])
                for w in WINDOWS_H]
    best_lag = LAGS_H[int(np.argmax(lag_corr))]
    best_win = WINDOWS_H[int(np.argmax(win_corr))]

    acc = df["rain_mm"].rolling(args.window, min_periods=1).sum()
    r_acc = float(acc.corr(df["inflow_m3s"]))

    ann = (df.assign(year=df["datetime"].dt.year)
             .groupby("year")
             .agg(rain=("rain_mm", "sum"),
                  inflow=("inflow_m3s", lambda s: s.mean() * MCM_PER_M3S_DAY * 365)))
    k_cfg = load_config().inflow["mcm_per_mm"]
    slope_ann = float(np.linalg.lstsq(ann[["rain"]].to_numpy(),
                                      ann["inflow"].to_numpy(), rcond=None)[0][0])

    ink, muted = "#1a1a1a", "#8a8a8a"
    fig, ax = plt.subplots(1, 3, figsize=(16.5, 5.2))

    wet = acc > 0.1
    x, y = acc[wet].to_numpy(), df["inflow_m3s"][wet].to_numpy()
    coef = np.polyfit(x, y, args.degree)
    r2 = 1.0 - ((y - np.polyval(coef, x)) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    med = (pd.DataFrame({"x": x, "y": y})
           .groupby(pd.cut(x, np.logspace(np.log10(0.1), np.log10(x.max()), 30)),
                    observed=True)
           .median().dropna())

    ax[0].scatter(x, y, s=5, alpha=0.18, color="#2b6cb0", edgecolors="none",
                  label="hourly pairs")
    xs = np.linspace(x.min(), x.max(), 300)
    ax[0].plot(xs, np.polyval(coef, xs), lw=2.0, color="#c44e52",
               label=f"degree-{args.degree} fit (R2 = {r2:.2f})")
    ax[0].plot(med["x"], med["y"], "o-", lw=1.6, ms=3.5, color="#f0a202",
               label="median per bin")
    ax[0].set_xscale("symlog", linthresh=0.1)
    ax[0].set_yscale("symlog", linthresh=0.01)
    ax[0].set_xlabel(f"rainfall accumulated over {args.window} h (mm)")
    ax[0].set_ylabel("inflow (m3/s)")
    ax[0].set_title(f"Hourly pairs  (r = {r_acc:.2f})", fontsize=11)
    ax[0].legend(fontsize=8, loc="upper left")
    ax[0].grid(alpha=0.3, which="both")

    ax[1].plot(LAGS_H, lag_corr, "o-", lw=1.8, ms=4, color="#c44e52",
               label="single hour of rain")
    ax[1].plot(WINDOWS_H, win_corr, "s--", lw=1.6, ms=4, color="#2b6cb0",
               label="rain accumulated over window")
    ax[1].axvline(best_win, ls=":", lw=1.2, color=muted)
    ax[1].annotate(f"best window {best_win} h", (best_win, max(win_corr)),
                   xytext=(8, -12), textcoords="offset points",
                   fontsize=8.5, color=muted)
    ax[1].set_xscale("log")
    ax[1].set_xlabel("hours")
    ax[1].set_ylabel("correlation with inflow")
    ax[1].set_title(f"Catchment response  (peak lag {best_lag} h)", fontsize=11)
    ax[1].legend(fontsize=8.5, loc="lower center")
    ax[1].grid(alpha=0.3, which="both")

    ax[2].scatter(ann["rain"], ann["inflow"], s=70, color="#2b6cb0",
                  edgecolors="white", linewidth=1.2, zorder=3)
    for yr, row in ann.iterrows():
        ax[2].annotate(str(yr)[-2:], (row["rain"], row["inflow"]),
                       xytext=(5, 4), textcoords="offset points",
                       fontsize=7.5, color=muted)
    xs = np.linspace(0, ann["rain"].max() * 1.05, 50)
    ax[2].plot(xs, slope_ann * xs, lw=1.8, color="#c44e52",
               label=f"fit: {slope_ann:.3f} MCM/mm")
    ax[2].plot(xs, k_cfg * xs, "--", lw=1.6, color="#2ca02c",
               label=f"config: {k_cfg:.3f} MCM/mm")
    ax[2].set_xlabel("annual rainfall (mm)")
    ax[2].set_ylabel("annual inflow (MCM)")
    ax[2].set_title(f"Annual totals  (r = {ann['rain'].corr(ann['inflow']):.2f})",
                    fontsize=11)
    ax[2].legend(fontsize=8.5, loc="upper left")
    ax[2].grid(alpha=0.3)

    for a in ax:
        a.tick_params(colors=muted)
        for s in a.spines.values():
            s.set_color("#dddddd")

    fig.suptitle("ERA5 hourly rainfall vs modelled inflow, 2006-2025",
                 fontsize=12, color=ink)
    fig.tight_layout()
    out = OUT_DIR / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"plot -> {args.out}")

    print(f"\n{len(df):,} paired hours, {len(ann)} years")
    print(f"same-hour correlation : {lag_corr[0]:.3f}")
    print(f"peak lag              : {best_lag} h  (r = {max(lag_corr):.3f})")
    print(f"best accumulation     : {best_win} h  (r = {max(win_corr):.3f})")
    print(f"\ndegree-{args.degree} fit  : "
          + "  ".join(f"{c:+.4g}x^{args.degree - i}" for i, c in enumerate(coef))
          + f"   R2 = {r2:.3f}")
    print(f"annual fit {slope_ann:.4f} MCM/mm vs config {k_cfg:.4f} - "
          f"a factor of {slope_ann / k_cfg:.1f}")


if __name__ == "__main__":
    main()
