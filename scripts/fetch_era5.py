"""Download ERA5 daily or hourly weather at the dam from the Open-Meteo archive.

Open-Meteo serves ERA5 without a key or a request queue, aggregates to daily
in the requested timezone, and computes FAO-56 Penman-Monteith ET0 server side.
The point is the dam itself; ERA5's grid is ~11 km, so the nearest cell centre
is returned and reported in the response. The environment and the analysis
scripts read the hourly file.

  uv run python scripts/fetch_era5.py
  uv run python scripts/fetch_era5.py --hourly
  uv run python scripts/fetch_era5.py --start 1996 --end 2025
"""

import argparse
import time
from pathlib import Path

import pandas as pd
import requests

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

URL = "https://archive-api.open-meteo.com/v1/archive"
DAM_LAT, DAM_LON = 22.71361, 70.48472
TIMEZONE = "Asia/Kolkata"
HOURLY_VARS = ["precipitation", "temperature_2m", "relative_humidity_2m"]
DAILY_VARS = [
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "relative_humidity_2m_mean",
    "et0_fao_evapotranspiration",
    "precipitation_sum",
    "wind_speed_10m_max",
    "shortwave_radiation_sum",
]


def fetch_window(lat: float, lon: float, start: str, end: str,
                 timeout: int = 300, retries: int = 3,
                 hourly: bool = False) -> pd.DataFrame:
    """Fetch one date range of ERA5 values.

    Args:
        lat: latitude in degrees.
        lon: longitude in degrees.
        start: first date as YYYY-MM-DD.
        end: last date as YYYY-MM-DD.
        timeout: per-request timeout in seconds.
        retries: attempts before giving up.
        hourly: request hourly values instead of daily aggregates.

    Returns:
        Frame with a date or datetime column plus one column per variable.

    Raises:
        RuntimeError: if every attempt fails.
    """
    key = "hourly" if hourly else "daily"
    params = {
        "latitude": lat, "longitude": lon,
        "start_date": start, "end_date": end,
        key: ",".join(HOURLY_VARS if hourly else DAILY_VARS),
        "timezone": TIMEZONE,
    }
    for attempt in range(retries):
        try:
            resp = requests.get(URL, params=params, timeout=timeout)
            resp.raise_for_status()
            block = resp.json()[key]
            col = "datetime" if hourly else "date"
            df = pd.DataFrame(block).rename(columns={"time": col})
            df[col] = pd.to_datetime(df[col])
            return df
        except Exception as exc:  # noqa: BLE001 - retry then report
            if attempt == retries - 1:
                raise RuntimeError(f"{start}..{end} failed: {exc}") from exc
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("unreachable")


def main():
    """Download the requested years and write one CSV."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", type=int, default=1996)
    ap.add_argument("--end", type=int, default=2025)
    ap.add_argument("--lat", type=float, default=DAM_LAT)
    ap.add_argument("--lon", type=float, default=DAM_LON)
    ap.add_argument("--chunk", type=int, default=10,
                    help="years per request; keeps each response modest")
    ap.add_argument("--hourly", action="store_true",
                    help="fetch hourly values instead of daily aggregates")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.hourly and args.chunk > 5:
        args.chunk = 5
    default = ("era5_hourly_aji_iv.csv" if args.hourly
               else "era5_daily_aji_iv.csv")
    args.out = args.out or str(DATA_DIR / default)

    print(f"ERA5 {'hourly' if args.hourly else 'daily'} at "
          f"{args.lat:.5f}, {args.lon:.5f}  {args.start}-{args.end}  ({TIMEZONE})")

    frames = []
    for y0 in range(args.start, args.end + 1, args.chunk):
        y1 = min(y0 + args.chunk - 1, args.end)
        df = fetch_window(args.lat, args.lon, f"{y0}-01-01", f"{y1}-12-31",
                          hourly=args.hourly)
        frames.append(df)
        print(f"  {y0}-{y1}  {len(df):,} rows")

    col = "datetime" if args.hourly else "date"
    out = pd.concat(frames).drop_duplicates(col).sort_values(col)
    out["year"] = out[col].dt.year
    out["doy"] = out[col].dt.dayofyear

    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest, index=False)

    print(f"\n{len(out):,} rows -> {dest}")
    cols = [c for c in out.columns if c not in (col, "year", "doy")]
    print(out[cols].describe().round(2).to_string())


if __name__ == "__main__":
    main()
