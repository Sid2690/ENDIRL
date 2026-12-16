"""Steady-state flood simulation: what release floods farmland downstream.

Steady-state (HAND / bathtub) approach:

  1. burn an assumed channel into the DEM (satellite DEMs have no bathymetry)
  2. compute HAND — height of each cell above the main stem
  3. split the reach into segments and give each its own rating curve, built by
     strip conveyance with a land-cover-dependent Manning's n
  4. for a release, each segment finds its own stage; the constricted ones flood
  5. write release -> hectares of cropland under >1 m water, as a reward lookup

Terrain comes from terrain_prep.py.

  uv run python -m terrain.flood_sim --burn-osm --snap-window 600 --corridor 0.8
"""

import argparse

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio.transform
from scipy import ndimage

from damrl.reservoir import MCM_PER_M3S_DAY
from terrain.terrain_prep import (
    DATA_DIR,
    DEM_RES_M,
    OUT_DIR,
    load_cropland,
    load_dam,
    load_dem,
    load_landcover,
    prepare_terrain,
    utm_epsg,
)

CHANNEL_DEPTH_M = 3.0     # (*) assumed channel depth burned into the DEM
CROP_FLOOD_DEPTH_M = 1.0  # water depth at which cropland counts as lost
SEGMENT_KM = 1.0          # sub-reach length for the per-segment rating curves

# manning's n by ESA WorldCover class
MANNING_BY_CLASS = {
    10: 0.100,   # tree cover
    20: 0.050,   # shrubland
    30: 0.045,   # grassland
    40: 0.045,   # (*) cropland
    50: 0.080,   # built-up
    60: 0.030,   # bare / sparse
    80: 0.030,   # permanent water
    90: 0.050,   # herbaceous wetland
    95: 0.070,   # mangroves
}
MANNING_DEFAULT = 0.040
MANNING_CHANNEL = 0.030   # (*) the burned main stem itself

STAGES_M = np.arange(0.25, 15.01, 0.25)
Q_GRID = np.concatenate([np.arange(0, 500, 10.0), np.arange(500, 4001, 50.0)])


def build_hand(z, terrain, channel_depth=CHANNEL_DEPTH_M):
    """Carve the channel, then measure every cell's height above it.

    Args:
        z: elevation grid in m.
        terrain: prepared Terrain holding the flow routing and stem mask.
        channel_depth: depth in m to burn the stem down by.

    Returns:
        Height above nearest drainage in m, inf where undrained.
    """
    z_burn = z.copy()
    z_burn[terrain.stem] -= channel_depth
    hand = terrain.flw.hand(drain=terrain.stem, elevtn=z_burn)
    return np.where(np.isfinite(hand), hand, np.inf)


def stem_profile(z, terrain):
    """Elevation and cumulative downstream distance along the stem.

    Args:
        z: elevation grid in m.
        terrain: prepared Terrain holding the ordered stem path.

    Returns:
        Tuple of distance in m, elevation in m, and the row and column indices
        of each stem cell.
    """
    idx = np.asarray(terrain.stem_path)
    rows, cols = np.unravel_index(idx, z.shape)
    step = np.hypot(np.diff(rows), np.diff(cols)) * DEM_RES_M
    dist = np.concatenate([[0.0], np.cumsum(step)])
    return dist, z[rows, cols], rows, cols


def fit_slope(dist, elev, fallback=1e-4):
    """Bed slope by least squares over the whole profile.

    Args:
        dist: cumulative downstream distance in m.
        elev: bed elevation in m at each distance.
        fallback: slope returned when the fit is unusable or non-positive.

    Returns:
        Bed slope in m/m, never below fallback.
    """
    ok = np.isfinite(elev)
    if ok.sum() < 3:
        return fallback
    slope = -np.polyfit(dist[ok], elev[ok], 1)[0]
    return max(float(slope), fallback)


def segment_reach(z, terrain, segment_km=SEGMENT_KM, local_slope=False):
    """Split the stem into sub-reaches and assign every corridor cell to one.

    Segments carry their own geometry but share the reach-wide slope, since a
    1 km drop sits inside GLO-30's vertical noise.

    Args:
        z: elevation grid in m.
        terrain: prepared Terrain holding the stem and corridor.
        segment_km: sub-reach length in km.
        local_slope: fit each segment its own slope instead of sharing one.

    Returns:
        Tuple of the segment index per cell, segment lengths in m, segment
        slopes in m/m, and the segment count.
    """
    dist, elev, rows, cols = stem_profile(z, terrain)
    seg_of_path = (dist // (segment_km * 1000)).astype(int)
    n_seg = int(seg_of_path.max()) + 1

    seg_of_stem = np.full(z.shape, -1, dtype=int)
    seg_of_stem[rows, cols] = seg_of_path

    _, idx = ndimage.distance_transform_edt(seg_of_stem < 0, return_indices=True)
    seg_ids = seg_of_stem[idx[0], idx[1]]

    reach_slope = fit_slope(dist, elev)
    lengths, slopes = [], []
    for j in range(n_seg):
        m = seg_of_path == j
        lengths.append(max(float(dist[m].max() - dist[m].min()), DEM_RES_M))
        slopes.append(fit_slope(dist[m], elev[m]) if local_slope else reach_slope)
    slopes = np.array(slopes)
    at_floor = int(np.sum(slopes <= 1.01e-4))
    print(f"Segments   : {n_seg} x ~{segment_km:.1f} km, slope "
          f"{slopes.min():.5f}-{slopes.max():.5f}"
          + (f" ({at_floor} at the noise floor)" if at_floor else ""))
    return seg_ids, np.array(lengths), slopes, n_seg


def roughness_map(landcover, stem):
    """Per-cell Manning's n from land cover, with the burned channel forced.

    Args:
        landcover: ESA WorldCover class codes per cell.
        stem: bool mask of the burned main stem.

    Returns:
        Manning's n per cell.
    """
    n_map = np.full(landcover.shape, MANNING_DEFAULT, dtype="float64")
    for cls, n in MANNING_BY_CLASS.items():
        n_map[landcover == cls] = n
    n_map[stem] = MANNING_CHANNEL
    return n_map


def segment_curves(hand, corridor, seg_ids, n_map, cropland, lengths, slopes, n_seg,
                   crop_depth=CROP_FLOOD_DEPTH_M):
    """Build a stage to discharge and damage table for every segment.

    Each wet cell is a strip of width cell_area / segment_length contributing
    K = (1/n) * w * d^(5/3); conveyance is summed before applying sqrt(slope).

    Args:
        hand: height above nearest drainage in m.
        corridor: bool mask of the floodplain corridor.
        seg_ids: segment index per cell.
        n_map: Manning's n per cell.
        cropland: bool mask of cropland cells.
        lengths: segment lengths in m.
        slopes: segment slopes in m/m.
        n_seg: number of segments.
        crop_depth: depth in m at which cropland counts as lost.

    Returns:
        One frame per segment with stage_m, discharge_m3s and cropland_ha.
    """
    cell_area = DEM_RES_M**2
    curves = []
    for j in range(n_seg):
        in_seg = corridor & (seg_ids == j)
        w = cell_area / lengths[j]
        sqrt_s = np.sqrt(slopes[j])
        h_seg, n_cells, crop_seg = hand[in_seg], n_map[in_seg], cropland[in_seg]

        rows = []
        for h in STAGES_M:
            wet = h_seg < h
            if not wet.any():
                rows.append((h, 0.0, 0.0))
                continue
            d = h - h_seg[wet]
            k = np.sum(w * d ** (5 / 3) / n_cells[wet])
            deep = crop_seg & (h_seg < h - crop_depth)
            rows.append((h, float(k * sqrt_s), float(deep.sum()) * cell_area / 1e4))
        curves.append(pd.DataFrame(rows, columns=["stage_m", "discharge_m3s",
                                                  "cropland_ha"]))
    return curves


def damage_curve(curves, q_grid=Q_GRID):
    """For each release, let every segment find its own stage, then sum damage.

    Args:
        curves: per-segment tables from segment_curves.
        q_grid: discharges in m3/s to evaluate.

    Returns:
        Frame with discharge_m3s, release_mcm_day, cropland_ha, max_stage_m
        and the index of the binding segment.
    """
    total = np.zeros(len(q_grid))
    stages = np.zeros((len(curves), len(q_grid)))
    for j, cv in enumerate(curves):
        q = cv["discharge_m3s"].values
        st = cv["stage_m"].values
        ha = cv["cropland_ha"].values
        order = np.argsort(q)
        stages[j] = np.interp(q_grid, q[order], st[order])
        total += np.interp(q_grid, q[order], ha[order])
    return pd.DataFrame({
        "discharge_m3s": q_grid,
        "release_mcm_day": q_grid * MCM_PER_M3S_DAY,
        "cropland_ha": total,
        "max_stage_m": stages.max(axis=0),
        "binding_segment": np.argmax(stages, axis=0),
    })


def make_plots(hand, corridor, stem, curve, dam_name, transform, dam_xy):
    """Render the HAND map and the damage curve.

    Args:
        hand: height above nearest drainage in m.
        corridor: bool mask of the floodplain corridor.
        stem: bool mask of the main stem.
        curve: frame returned by damage_curve.
        dam_name: name used in the plot titles.
        transform: affine transform of the raster grid.
        dam_xy: dam position in projected coordinates.
    """
    OUT_DIR.mkdir(exist_ok=True)

    rr, cc = np.where(corridor)
    r0, c0 = rr.min(), cc.min()
    sl = (slice(r0, rr.max() + 1), slice(c0, cc.max() + 1))
    disp = np.where(corridor & np.isfinite(hand), hand, np.nan)[sl]

    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(np.clip(disp, 0, 15), cmap="cividis_r")
    ax.imshow(np.where(stem[sl], 1.0, np.nan), cmap="cool", vmin=0, vmax=1)
    row, col = rasterio.transform.rowcol(transform, *dam_xy)
    ax.plot(col - c0, row - r0, marker="v", color="red", markersize=13,
            markeredgecolor="k", label=dam_name)
    ax.legend(loc="upper right")
    fig.colorbar(im, ax=ax, label="Height above main stem (m)")
    ax.set_title(f"HAND — downstream corridor of {dam_name}")
    ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(OUT_DIR / "hand.png", dpi=130)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(curve["discharge_m3s"], curve["max_stage_m"], lw=2)
    ax.set_xlabel("Release (m³/s)"); ax.set_ylabel("Stage in the binding segment (m)")
    ax.set_title("Rating curve — most constricted sub-reach"); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "rating_curve.png", dpi=130)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(curve["discharge_m3s"], curve["cropland_ha"], lw=2, color="#c44e52")
    ax.set_xlabel("Release (m³/s)")
    ax.set_ylabel(f"Cropland under >{CROP_FLOOD_DEPTH_M:.0f} m water (ha)")
    ax.set_title("Release → farmland inundated"); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "flood_curve.png", dpi=130)
    print(f"Plots      : written to {OUT_DIR}/")


def main():
    """Build the flood damage curve in data/ and its plots in outputs/."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--burn-osm", action="store_true",
                    help="carve OSM river centerlines into the DEM before routing")
    ap.add_argument("--burn-depth", type=float, default=5.0)
    ap.add_argument("--corridor", type=float, default=0.8,
                    help="floodplain half-width in km used as conveyance area")
    ap.add_argument("--snap-window", type=float, default=2000.0)
    ap.add_argument("--segment", type=float, default=SEGMENT_KM,
                    help="sub-reach length in km")
    ap.add_argument("--local-slope", action="store_true",
                    help="fit slope per segment (noisy below ~5 km on a 30 m DEM)")
    args = ap.parse_args()

    dam_name, lat, lon = load_dam()
    crs = utm_epsg(lat, lon)
    print(f"Dam        : {dam_name} @ {lat:.4f}N {lon:.4f}E   projecting to {crs}")

    dem = load_dem(lat, lon, crs)
    z = dem.values.astype("float64")
    z[z <= -1000] = np.nan
    transform = dem.rio.transform()

    p = gpd.GeoSeries(gpd.points_from_xy([lon], [lat]), crs="EPSG:4326").to_crs(crs)
    dam_xy = (float(p.x.iloc[0]), float(p.y.iloc[0]))

    terrain = prepare_terrain(
        z, transform, crs, lat, lon, dam_xy,
        burn_osm=args.burn_osm, burn_depth=args.burn_depth,
        snap_window_m=args.snap_window, corridor_m=args.corridor * 1000,
    )
    corridor = terrain.corridor

    landcover = load_landcover(lat, lon, crs, z.shape, transform)
    cropland = load_cropland(lat, lon, crs, z.shape, transform)
    n_map = roughness_map(landcover, terrain.stem)

    dist, elev, _, _ = stem_profile(z, terrain)
    slope_fit = fit_slope(dist, elev)
    slope_minmax = (np.nanmax(elev) - np.nanmin(elev)) / terrain.reach_len
    print(f"Slope      : least-squares {slope_fit:.5f}  "
          f"(max-min would give {slope_minmax:.5f})")

    hand = build_hand(z, terrain)
    seg_ids, lengths, slopes, n_seg = segment_reach(z, terrain, args.segment,
                                                   local_slope=args.local_slope)
    curves = segment_curves(hand, corridor, seg_ids, n_map, cropland,
                            lengths, slopes, n_seg)
    curve = damage_curve(curves)

    OUT_DIR.mkdir(exist_ok=True)
    curve.to_csv(DATA_DIR / "flood_curve.csv", index=False)
    make_plots(hand, corridor, terrain.stem, curve, dam_name, transform, dam_xy)

    crop_corridor = float((cropland & corridor).sum()) * DEM_RES_M**2 / 1e4
    n_mean = float(np.mean(n_map[corridor]))
    print("\n" + "=" * 70)
    print(f"  Cropland in the {dam_name} corridor: {crop_corridor:,.0f} ha")
    print(f"  Mean floodplain n = {n_mean:.3f}  (previously a flat 0.035)")
    print(f"  Damage = hectares under >{CROP_FLOOD_DEPTH_M:.0f} m of water\n")
    print(f"  {'release m3/s':>13} {'MCM/day':>9} {'stage m':>9} "
          f"{'cropland ha':>12} {'seg':>5}")
    for q_ref in (50, 100, 200, 400, 800, 1600):
        r = curve.iloc[int(np.argmin(np.abs(curve["discharge_m3s"] - q_ref)))]
        print(f"  {q_ref:>13,} {r['release_mcm_day']:>9.1f} {r['max_stage_m']:>9.2f} "
              f"{r['cropland_ha']:>12,.0f} {int(r['binding_segment']):>5}")
    print("=" * 70)
    print(f"\nReward lookup written to {DATA_DIR / 'flood_curve.csv'}")
    print("  interpolate cropland_ha against discharge_m3s for the penalty term")


if __name__ == "__main__":
    main()
