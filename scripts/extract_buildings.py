"""Cut the local study area out of a Google Open Buildings tile.

The published tiles are S2 level-4 cells — the one covering Gujarat (tile 395)
is ~8 GB uncompressed and spans most of western India. This slices out just the
DEM footprint used by terrain_prep and writes it to its own CSV.

Latitude and longitude are the first two columns and appear before the quoted
WKT geometry, so the file can be filtered line-by-line without parsing CSV.

  uv run python scripts/extract_buildings.py
  uv run python scripts/extract_buildings.py --src data/395_buildings.csv --min-confidence 0.75
"""

import argparse
import subprocess
from pathlib import Path

from terrain.terrain_prep import BOX_DEG, DATA_DIR, load_dam


def main():
    """Extract the local bounding box from the Google Open Buildings tile.

    Raises:
        SystemExit: if the tile has not been downloaded.
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default=str(DATA_DIR / "395_buildings.csv"),
                    help="downloaded Open Buildings tile CSV")
    ap.add_argument("--out", default=None, help="output CSV (default: data/buildings_google_<dam>.csv)")
    ap.add_argument("--box-deg", type=float, default=BOX_DEG,
                    help="half-width of the extract box in degrees (matches the DEM)")
    ap.add_argument("--min-confidence", type=float, default=0.0,
                    help="drop detections below this confidence (0 keeps everything)")
    args = ap.parse_args()

    src = Path(args.src)
    if not src.exists():
        raise SystemExit(f"tile not found: {src}")

    dam_name, lat, lon = load_dam()
    slug = dam_name.strip().lower().replace(" ", "_")
    out = Path(args.out) if args.out else DATA_DIR / f"buildings_google_{slug}.csv"

    lat0, lat1 = lat - args.box_deg, lat + args.box_deg
    lon0, lon1 = lon - args.box_deg, lon + args.box_deg
    km = args.box_deg * 111 * 2

    print(f"Dam        : {dam_name} @ {lat:.4f}N {lon:.4f}E")
    print(f"Box        : {lat0:.4f}-{lat1:.4f}N  {lon0:.4f}-{lon1:.4f}E  (~{km:.0f}x{km:.0f} km)")
    print(f"Source     : {src} ({src.stat().st_size / 1e9:.1f} GB)")
    print("Scanning   : streaming the tile, this takes a few minutes ...")

    # columns: $1=latitude $2=longitude $4=confidence
    prog = (
        f'NR==1 {{ print; next }} '
        f'$1>={lat0} && $1<={lat1} && $2>={lon0} && $2<={lon1} '
        f'&& $4>={args.min_confidence} {{ print }}'
    )
    with out.open("w") as fh:
        subprocess.run(["awk", "-F,", prog, str(src)], stdout=fh, check=True)

    n = sum(1 for _ in out.open()) - 1
    print(f"Extracted  : {n:,} buildings -> {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
