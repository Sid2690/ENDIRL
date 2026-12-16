"""Terrain data preparation for the flood simulation.

Everything the simulation needs before any hydraulics happen:

  1. locate the dam from dam.kml
  2. fetch a Copernicus GLO-30 DEM and reproject it to UTM (metres)
  3. optionally burn OSM river centerlines in so routing survives flat water
  4. flow-route the DEM: drainage network, main stem downstream, corridor
  5. render satellite maps to check the routing found the right river

Run standalone to produce the check maps:

  uv run python -m terrain.terrain_prep --burn-osm --snap-window 600
  uv run python -m terrain.terrain_prep --upstream-area 2 --reach 30
  uv run python -m terrain.terrain_prep --zoom 14 --scale 4      # finer imagery
"""

import argparse

import geopandas as gpd
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import odc.stac
import pandas as pd
import planetary_computer
import pyflwdir
import pystac_client
import rasterio.enums
import rasterio.features
import rasterio.transform
import rioxarray  # noqa: F401  (registers the .rio accessor)
import xarray as xr
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from typing import NamedTuple

from scipy import ndimage

from damrl.config import DATA_DIR, OUT_DIR

DEM_CACHE = DATA_DIR / "dem_glo30_utm.tif"

DAM_NAME_MATCH = "aji"
DAM_DISTRICT = "Jamnagar"

BOX_DEG = 0.30          # half-width of the DEM download box (~33 km)
DEM_RES_M = 30.0
REACH_KM = 20.0         # how far downstream to analyse
CORRIDOR_M = 3000.0     # floodplain half-width considered either side of the stem
STREAM_UPAREA_KM2 = 5.0  # drainage area above which a cell counts as stream


def utm_epsg(lat: float, lon: float) -> str:
    """Pick the UTM zone covering a point.

    Args:
        lat: latitude in degrees.
        lon: longitude in degrees.

    Returns:
        EPSG code as a string, northern or southern hemisphere.
    """
    zone = int((lon + 180) // 6) + 1
    return f"EPSG:{32600 + zone if lat >= 0 else 32700 + zone}"


def load_dam():
    """Locate the dam in the KML reservoir layer.

    Returns:
        Tuple of dam name, latitude and longitude in degrees.
    """
    reservoirs = gpd.read_file(DATA_DIR / "dam.kml")
    row = reservoirs[
        reservoirs["dm_name"].str.contains(DAM_NAME_MATCH, case=False, na=False)
        & (reservoirs["district"] == DAM_DISTRICT)
    ].iloc[0]
    c = row.geometry.centroid
    return row["dm_name"], float(c.y), float(c.x)


def load_dem(lat: float, lon: float, crs: str) -> xr.DataArray:
    """Fetch or load the Copernicus GLO-30 DEM around the dam.

    Args:
        lat: dam latitude in degrees.
        lon: dam longitude in degrees.
        crs: target CRS to reproject into.

    Returns:
        Elevation in m on the target CRS grid.

    Raises:
        RuntimeError: if no DEM tiles cover the area.
    """
    if DEM_CACHE.exists():
        print(f"DEM        : cached {DEM_CACHE}")
        return rioxarray.open_rasterio(DEM_CACHE).squeeze(drop=True)

    print("DEM        : fetching Copernicus GLO-30 from Planetary Computer ...")
    bbox = [lon - BOX_DEG, lat - BOX_DEG, lon + BOX_DEG, lat + BOX_DEG]
    cat = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
    )
    items = list(cat.search(collections=["cop-dem-glo-30"], bbox=bbox).items())
    if not items:
        raise RuntimeError("no DEM tiles returned for this bbox")

    ds = odc.stac.load(
        items, bands=["data"], bbox=bbox, crs=crs, resolution=DEM_RES_M,
    )
    dem = ds["data"].isel(time=0) if "time" in ds.dims else ds["data"]
    dem = dem.rio.write_crs(crs)
    DEM_CACHE.parent.mkdir(exist_ok=True)
    dem.rio.to_raster(DEM_CACHE)
    print(f"DEM        : saved {DEM_CACHE}  shape={dem.shape}")
    return dem


STREAM_C = "#00e5ff"     # recognised stream network
STEM_C = "#ff00ff"       # main stem downstream of the dam
CORRIDOR_C = "#ff9500"   # floodplain corridor outline

BURN_CACHE = DATA_DIR / "osm_waterway_mask.npy"
CROP_CACHE = DATA_DIR / "cropland_mask.npy"
LANDCOVER_CACHE = DATA_DIR / "landcover.npy"

# ESA WorldCover class codes
WC_CROPLAND = 40
WC_BUILT_UP = 50
BUILDING_C = "#ffe100"   # settlement footprints
CROPLAND_C = "#b388ff"   # ESA WorldCover cropland

GOOGLE_TILES_URL = (
    "https://openbuildings-public-dot-gweb-research.uw.r.appspot.com/public/tiles.geojson"
)
GOOGLE_MIN_CONFIDENCE = 0.70


class Terrain(NamedTuple):
    """Everything the flood simulation needs from the routed DEM."""

    flw: object          # pyflwdir FlwdirRaster, for HAND
    stream: np.ndarray   # bool: recognised drainage network
    stem: np.ndarray     # bool: main stem downstream of the dam
    corridor: np.ndarray  # bool: floodplain band either side of the stem
    uparea: np.ndarray   # km2 draining through each cell
    snap_xy: tuple       # dam position snapped onto the channel
    reach_len: float     # m of main stem traced
    stem_path: np.ndarray  # ordered flat indices along the stem, dam -> downstream


def _fetch_worldcover(label, lat, lon, crs, shape, transform):
    """Download ESA WorldCover and regrid it onto the DEM grid.

    Args:
        label: padded prefix for the progress message.
        lat: dam latitude in degrees.
        lon: dam longitude in degrees.
        crs: target CRS.
        shape: shape of the DEM grid to match.
        transform: affine transform of the DEM grid.

    Returns:
        Array of class codes, or None when no tile covers the box.
    """
    print(f"{label}: fetching ESA WorldCover from Planetary Computer ...")
    bbox = [lon - BOX_DEG, lat - BOX_DEG, lon + BOX_DEG, lat + BOX_DEG]
    cat = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
    )
    items = list(cat.search(collections=["esa-worldcover"], bbox=bbox).items())
    if not items:
        return None

    # several yearly releases can cover the box; keep the latest
    items = [max(items, key=lambda i: i.properties.get("start_datetime", ""))]
    ds = odc.stac.load(items, bands=["map"], bbox=bbox, crs=crs,
                       resolution=DEM_RES_M, resampling="mode")
    lc = ds["map"].isel(time=0) if "time" in ds.dims else ds["map"]
    lc = lc.rio.write_crs(crs).rio.reproject_match(
        xr.DataArray(np.zeros(shape), dims=("y", "x")).rio.write_crs(crs)
        .rio.write_transform(transform),
        resampling=rasterio.enums.Resampling.mode,
    )
    return lc.values


def load_landcover(lat, lon, crs, shape, transform):
    """Full ESA WorldCover class raster on the DEM grid.

    Args:
        lat: dam latitude in degrees.
        lon: dam longitude in degrees.
        crs: target CRS.
        shape: shape of the DEM grid to match.
        transform: affine transform of the DEM grid.

    Returns:
        Class codes per cell, 10 for tree cover through 95 for mangroves;
        zeros when no tile covers the box.
    """
    if LANDCOVER_CACHE.exists():
        print(f"Landcover  : cached {LANDCOVER_CACHE}")
        return np.load(LANDCOVER_CACHE)

    codes = _fetch_worldcover("Landcover  ", lat, lon, crs, shape, transform)
    if codes is None:
        print("Landcover  : no WorldCover tiles — returning zeros")
        return np.zeros(shape, dtype="uint8")
    arr = codes.astype("uint8")
    DATA_DIR.mkdir(exist_ok=True)
    np.save(LANDCOVER_CACHE, arr)
    classes, counts = np.unique(arr, return_counts=True)
    top = sorted(zip(counts, classes), reverse=True)[:4]
    print("Landcover  : " + ", ".join(f"class {c}={100 * n / arr.size:.0f}%" for n, c in top))
    return arr


def load_cropland(lat, lon, crs, shape, transform):
    """Cropland mask on the DEM grid, from ESA WorldCover class 40.

    Resampled with `mode`, so each 30 m cell takes its dominant 10 m class.

    Args:
        lat: dam latitude in degrees.
        lon: dam longitude in degrees.
        crs: target CRS.
        shape: shape of the DEM grid to match.
        transform: affine transform of the DEM grid.

    Returns:
        Bool mask, True where the cell is cropland.
    """
    if CROP_CACHE.exists():
        mask = np.load(CROP_CACHE)
        print(f"Cropland   : cached {CROP_CACHE} "
              f"({mask.sum() * DEM_RES_M**2 / 1e6:,.0f} km2)")
        return mask

    codes = _fetch_worldcover("Cropland   ", lat, lon, crs, shape, transform)
    if codes is None:
        print("Cropland   : no WorldCover tiles — returning empty mask")
        return np.zeros(shape, dtype=bool)
    mask = (codes == WC_CROPLAND)
    print(f"Cropland   : {mask.sum():,} cells "
          f"({mask.sum() * DEM_RES_M**2 / 1e6:,.0f} km2 of {shape[0] * shape[1] * DEM_RES_M**2 / 1e6:,.0f})")
    DATA_DIR.mkdir(exist_ok=True)
    np.save(CROP_CACHE, mask)
    return mask


def _buildings_cache(source):
    """Cache path for a building source.

    Args:
        source: source name, currently 'google'.

    Returns:
        Path to the .npy cache for that source.
    """
    return DATA_DIR / f"buildings_{source}.npy"


def load_buildings_google(lat, lon, crs, dist_m, min_confidence=GOOGLE_MIN_CONFIDENCE):
    """Building centroids from Google Open Buildings v3.

    Uses the local slice cut by extract_buildings.py when present, otherwise
    streams and filters the S2-cell tile. The result is cached either way.

    Args:
        lat: dam latitude in degrees.
        lon: dam longitude in degrees.
        crs: target CRS.
        dist_m: half-width in m of the box to keep.
        min_confidence: minimum detection confidence to accept.

    Returns:
        Array of (x, y) centroids in projected coordinates.
    """
    import gzip
    import io

    import requests
    from shapely.geometry import Point

    half_deg = dist_m / 111_000
    lo_lat, hi_lat = lat - half_deg, lat + half_deg
    lo_lon, hi_lon = lon - half_deg, lon + half_deg

    local = sorted(DATA_DIR.glob("buildings_google_*.csv"))
    if local:
        df = pd.read_csv(local[0], usecols=["latitude", "longitude", "confidence"])
        n_all = len(df)
        df = df[
            df["latitude"].between(lo_lat, hi_lat)
            & df["longitude"].between(lo_lon, hi_lon)
            & (df["confidence"] >= min_confidence)
        ]
        print(f"Buildings  : {len(df):,} of {n_all:,} from {local[0]} "
              f"(confidence >= {min_confidence})")
        pts = gpd.GeoSeries(
            gpd.points_from_xy(df["longitude"].values, df["latitude"].values),
            crs="EPSG:4326",
        ).to_crs(crs)
        return np.c_[pts.x.values, pts.y.values]

    print("Buildings  : no local extract — locating Google Open Buildings tile ...")
    tiles = gpd.read_file(GOOGLE_TILES_URL)
    hit = tiles[tiles.contains(Point(lon, lat))]
    if hit.empty:
        print("Buildings  : no Google tile covers this point")
        return np.empty((0, 2))
    row = hit.iloc[0]
    print(f"Buildings  : tile {row['tile_id']} ({row['size_mb']:,.0f} MB compressed) "
          f"— streaming and filtering to the bbox, this takes a while")

    keep, seen, mb = [], 0, 0
    with requests.get(row["tile_url"], stream=True, timeout=120) as resp:
        resp.raise_for_status()
        raw = gzip.GzipFile(fileobj=resp.raw)
        reader = pd.read_csv(
            io.TextIOWrapper(raw, encoding="utf-8"),
            usecols=["latitude", "longitude", "confidence"],
            chunksize=500_000,
        )
        for chunk in reader:
            seen += len(chunk)
            sel = chunk[
                chunk["latitude"].between(lo_lat, hi_lat)
                & chunk["longitude"].between(lo_lon, hi_lon)
                & (chunk["confidence"] >= min_confidence)
            ]
            if len(sel):
                keep.append(sel[["longitude", "latitude"]].to_numpy())
            if seen // 5_000_000 > mb:
                mb = seen // 5_000_000
                found = sum(len(k) for k in keep)
                print(f"Buildings  : scanned {seen / 1e6:.0f}M rows, kept {found:,}")

    if not keep:
        print("Buildings  : none found in the bbox")
        return np.empty((0, 2))
    lonlat = np.vstack(keep)
    print(f"Buildings  : {len(lonlat):,} Google footprints "
          f"(confidence >= {min_confidence}) from {seen / 1e6:.0f}M rows")
    pts = gpd.GeoSeries(gpd.points_from_xy(lonlat[:, 0], lonlat[:, 1]),
                        crs="EPSG:4326").to_crs(crs)
    return np.c_[pts.x.values, pts.y.values]


def load_buildings(source, lat, lon, crs, dist_m):
    """Settlement points in projected coordinates.

    Args:
        source: 'google' or 'none'.
        lat: dam latitude in degrees.
        lon: dam longitude in degrees.
        crs: target CRS.
        dist_m: half-width in m of the box to keep.

    Returns:
        Array of (x, y) centroids; empty when source is 'none'.

    Raises:
        ValueError: if the source is not recognised.
    """
    if source == "none":
        return np.empty((0, 2))

    cache = _buildings_cache(source)
    if cache.exists():
        pts = np.load(cache)
        print(f"Buildings  : cached {cache} ({len(pts):,} points)")
        return pts

    if source != "google":
        raise ValueError(f"unknown building source {source!r}")
    pts = load_buildings_google(lat, lon, crs, dist_m)

    DATA_DIR.mkdir(exist_ok=True)
    np.save(cache, pts)
    return pts


def osm_waterway_mask(lat, lon, crs, shape, transform, dist_m):
    """Rasterise the OSM river centerlines onto the DEM grid.

    Cached, since Overpass is slow.

    Args:
        lat: dam latitude in degrees.
        lon: dam longitude in degrees.
        crs: target CRS.
        shape: shape of the DEM grid to match.
        transform: affine transform of the DEM grid.
        dist_m: half-width in m of the query box.

    Returns:
        Bool mask, True on cells crossed by a waterway.
    """
    if BURN_CACHE.exists():
        print(f"Burn       : cached {BURN_CACHE}")
        return np.load(BURN_CACHE)

    import osmnx as ox

    ox.settings.requests_timeout = 180
    print("Burn       : querying OSM waterways (one Overpass call) ...")
    try:
        g = ox.features_from_point(
            (lat, lon), tags={"waterway": ["river", "stream", "canal"]}, dist=dist_m
        )
        lines = [gm for gm in g.to_crs(crs).geometry if gm is not None and not gm.is_empty]
        print(f"Burn       : {len(lines)} waterway features")
    except Exception as exc:  # noqa: BLE001 - OSM is best-effort
        print(f"Burn       : OSM query failed ({exc}) — routing on the raw DEM")
        lines = []

    mask = (
        np.zeros(shape, dtype=bool) if not lines
        else rasterio.features.rasterize(
            lines, out_shape=shape, transform=transform, default_value=1, dtype="uint8"
        ).astype(bool)
    )
    np.save(BURN_CACHE, mask)
    return mask


def recognise_streams(z, transform, dam_xy, upstream_area_km2, reach_km, corridor_m,
                      z_route=None, snap_window_m=2000.0):
    """Flow-route the DEM and pull out the stream network and main stem.

    Args:
        z: elevation grid in m, reported against.
        transform: affine transform of the grid.
        dam_xy: dam position in projected coordinates.
        upstream_area_km2: drainage area in km2 above which a cell is stream.
        reach_km: how far downstream to trace the stem.
        corridor_m: floodplain half-width in m either side of the stem.
        z_route: burned elevations to route on; z is used when None.
        snap_window_m: half-width in m of the window to snap the dam within.

    Returns:
        A Terrain with the routing, stream and stem masks, corridor, upstream
        area, snapped dam position, traced reach length and stem path.
    """
    print("Routing    : flow direction + accumulation ...")
    flw = pyflwdir.from_dem(data=z if z_route is None else z_route,
                            nodata=np.nan, transform=transform, latlon=False)
    uparea = flw.upstream_area(unit="km2")
    stream = uparea > upstream_area_km2
    print(f"Streams    : {stream.sum():,} cells above {upstream_area_km2} km2 "
          f"({stream.sum() * DEM_RES_M**2 / 1e6:.0f} km2 of channel)")

    row, col = rasterio.transform.rowcol(transform, *dam_xy)
    win = int(snap_window_m / DEM_RES_M)
    r0, r1 = max(0, row - win), min(z.shape[0], row + win)
    c0, c1 = max(0, col - win), min(z.shape[1], col + win)
    sub = np.where(stream[r0:r1, c0:c1], uparea[r0:r1, c0:c1], -1)
    sr, sc = np.unravel_index(np.argmax(sub), sub.shape)
    snap_row, snap_col = r0 + sr, c0 + sc
    snap_dist = np.hypot(snap_row - row, snap_col - col) * DEM_RES_M
    print(f"Snap       : dam moved {snap_dist:,.0f} m (window {snap_window_m:,.0f} m) "
          f"onto a cell draining {sub.max():,.1f} km2")

    paths, dists = flw.path(
        idxs=np.array([snap_row * z.shape[1] + snap_col]),
        max_length=reach_km * 1000, unit="m",
    )
    stem = np.zeros(z.size, dtype=bool)
    stem[paths[0]] = True
    stem = stem.reshape(z.shape)
    print(f"Main stem  : {len(paths[0]):,} cells, {float(dists[0]) / 1000:.1f} km traced")

    corridor = ndimage.distance_transform_edt(~stem, sampling=DEM_RES_M) <= corridor_m
    snap_xy = rasterio.transform.xy(transform, snap_row, snap_col)
    return Terrain(flw=flw, stream=stream, stem=stem, corridor=corridor, uparea=uparea,
                   snap_xy=snap_xy, reach_len=float(dists[0]), stem_path=paths[0])


def prepare_terrain(z, transform, crs, lat, lon, dam_xy, *, burn_osm=False,
                    burn_depth=5.0, upstream_area_km2=STREAM_UPAREA_KM2,
                    reach_km=REACH_KM, corridor_m=CORRIDOR_M, snap_window_m=2000.0):
    """Optionally burn OSM streams into the DEM, then route it.

    Args:
        z: elevation grid in m.
        transform: affine transform of the grid.
        crs: CRS of the grid.
        lat: dam latitude in degrees.
        lon: dam longitude in degrees.
        dam_xy: dam position in projected coordinates.
        burn_osm: carve OSM waterways into a routing copy of the DEM.
        burn_depth: depth in m to carve.
        upstream_area_km2: drainage area in km2 above which a cell is stream.
        reach_km: how far downstream to trace the stem.
        corridor_m: floodplain half-width in m either side of the stem.
        snap_window_m: half-width in m of the window to snap the dam within.

    Returns:
        The prepared Terrain from recognise_streams.
    """
    z_route = None
    if burn_osm:
        burn = osm_waterway_mask(lat, lon, crs, z.shape, transform,
                                 dist_m=int(BOX_DEG * 111_000))
        if burn.any():
            z_route = z.copy()
            z_route[burn] -= burn_depth
            print(f"Burn       : carved {burn_depth:.0f} m into {burn.sum():,} cells")
    return recognise_streams(z, transform, dam_xy, upstream_area_km2, reach_km,
                             corridor_m, z_route=z_route, snap_window_m=snap_window_m)


def render_height(z, transform, dam_xy, dam_name, scale=2, cmap="cividis"):
    """Render a hillshaded elevation map to height_map_<dam>.png.

    Args:
        z: elevation grid in m.
        transform: affine transform of the grid.
        dam_xy: dam position in projected coordinates.
        dam_name: name used in the output filename.
        scale: output resolution multiplier.
        cmap: matplotlib colormap for elevation.
    """
    from matplotlib.colors import LightSource, Normalize

    h, w = z.shape
    dpi = 100
    left, bottom, right, top = rasterio.transform.array_bounds(h, w, transform)
    extent = (left, right, bottom, top)

    lo, hi = float(np.nanmin(z)), float(np.nanmax(z))
    norm = Normalize(vmin=min(lo, -2.0), vmax=hi)
    cmap = plt.get_cmap(cmap)

    fig = plt.figure(figsize=(w * scale / dpi, h * scale / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, top)

    zf = np.nan_to_num(z, nan=lo)
    shaded = LightSource(azdeg=315, altdeg=45).shade(
        zf, cmap=cmap, norm=norm, blend_mode="soft",
        vert_exag=25, dx=DEM_RES_M, dy=DEM_RES_M,
    )
    ax.imshow(shaded, extent=extent, origin="upper", interpolation="nearest")

    stroke = [pe.withStroke(linewidth=3, foreground="black")]
    ax.plot(*dam_xy, marker="v", color="red", markersize=18, markeredgecolor="w",
            markeredgewidth=1.6, zorder=6)
    ax.annotate(dam_name, dam_xy, xytext=(16, 16), textcoords="offset points",
                color="white", fontsize=17, fontweight="bold", zorder=6,
                path_effects=stroke)

    x0 = left + 0.04 * (right - left)
    y0 = bottom + 0.04 * (top - bottom)
    ax.plot([x0, x0 + 10_000], [y0, y0], color="w", lw=5, solid_capstyle="butt",
            zorder=6, path_effects=[pe.withStroke(linewidth=8, foreground="black")])
    ax.text(x0 + 5_000, y0 + 0.008 * (top - bottom), "10 km", ha="center",
            va="bottom", fontsize=15, fontweight="bold", color="w", zorder=6,
            path_effects=stroke)

    cax = fig.add_axes([0.90, 0.70, 0.014, 0.20])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.set_label("Elevation (m)", fontsize=13, color="w")
    cb.ax.tick_params(labelsize=11, colors="w")
    cb.outline.set_edgecolor("w")
    for t in cb.ax.get_yticklabels() + [cb.ax.yaxis.label]:
        t.set_path_effects(stroke)

    slug = dam_name.strip().lower().replace(" ", "_")
    name = f"height_map_{slug}.png"
    OUT_DIR.mkdir(exist_ok=True)
    fig.savefig(OUT_DIR / name, dpi=dpi)
    plt.close(fig)
    print(f"Saved      : {OUT_DIR / name}  (GLO-30 elevation, {lo:.0f}-{hi:.0f} m)")


def render(z, stream, stem, corridor, transform, crs, dam_xy, snap_xy,
           dam_name, lat, lon, basemap=True, scale=2, zoom=13, buildings=None,
           cropland=None, crop_frac=(0.40, 0.40, 0.64, 0.58)):
    """Write the map as separate layered images, all from one tile fetch.

    Produces basemap_<dam>.png, basemap_buildings_<dam>.png,
    basemap_cropland_<dam>.png and basemap_with_stream_<dam>.png, each with a
    crop_<name>.png cut from the full-resolution render.

    Args:
        z: elevation grid in m, used when no basemap tiles are available.
        stream: bool mask of the recognised drainage network.
        stem: bool mask of the main stem below the dam.
        corridor: bool mask of the floodplain corridor.
        transform: affine transform of the grid.
        crs: CRS of the grid.
        dam_xy: dam position in projected coordinates.
        snap_xy: dam position snapped onto the channel.
        dam_name: name used in the output filenames.
        lat: dam latitude in degrees.
        lon: dam longitude in degrees.
        basemap: fetch Esri World Imagery tiles behind the layers.
        scale: pixels rendered per DEM cell.
        zoom: basemap tile zoom level.
        buildings: settlement centroids to draw, or None.
        cropland: cropland mask to draw, or None.
        crop_frac: (x0, y0, x1, y1) fractions defining the zoomed crop.
    """
    h, w = z.shape
    dpi = 100
    left, bottom, right, top = rasterio.transform.array_bounds(h, w, transform)
    extent = (left, right, bottom, top)
    xs = np.linspace(left + DEM_RES_M / 2, right - DEM_RES_M / 2, w)
    ys = np.linspace(top - DEM_RES_M / 2, bottom + DEM_RES_M / 2, h)

    fig = plt.figure(figsize=(w * scale / dpi, h * scale / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, top)

    drawn_basemap = False
    if basemap:
        try:
            import contextily as cx
            res = 156543.03 * np.cos(np.radians(lat)) / 2**zoom
            print(f"Basemap    : Esri World Imagery, zoom {zoom} (~{res:.1f} m/px), "
                  f"canvas {scale}x ({DEM_RES_M / scale:.0f} m/px)")
            cx.add_basemap(ax, crs=crs, source=cx.providers.Esri.WorldImagery,
                           zoom=zoom, attribution_size=7)
            drawn_basemap = True
        except Exception as exc:  # noqa: BLE001 - tiles are best-effort
            print(f"Basemap    : tiles unavailable ({exc}) — using elevation instead")
    if not drawn_basemap:
        ax.imshow(z, extent=extent, origin="upper", cmap="gist_earth")

    slug = dam_name.strip().lower().replace(" ", "_")
    OUT_DIR.mkdir(exist_ok=True)
    stroke = [pe.withStroke(linewidth=3, foreground="black")]

    def save(name, note):
        """Write one layer and its zoomed crop.

        Args:
            name: output filename.
            note: short description printed with the path.
        """
        fig.savefig(OUT_DIR / name, dpi=dpi)
        print(f"Saved      : {OUT_DIR / name}  ({note})")
        try:
            from PIL import Image

            src = Image.open(OUT_DIR / name)
            iw, ih = src.size
            x0, y0, x1, y1 = crop_frac
            src.crop((int(iw * x0), int(ih * y0), int(iw * x1), int(ih * y1))).save(
                OUT_DIR / f"crop_{name}"
            )
        except Exception as exc:  # noqa: BLE001
            print(f"Crop       : skipped for {name} ({exc})")

    def scale_bar():
        """Draw a 10 km scale bar.

        Returns:
            The artists added, so they can be removed between layers.
        """
        x0 = left + 0.04 * (right - left)
        y0 = bottom + 0.04 * (top - bottom)
        out = ax.plot([x0, x0 + 10_000], [y0, y0], color="w", lw=5,
                      solid_capstyle="butt", zorder=6,
                      path_effects=[pe.withStroke(linewidth=8, foreground="black")])
        out.append(ax.text(x0 + 5_000, y0 + 0.008 * (top - bottom), "10 km",
                           ha="center", va="bottom", fontsize=15, fontweight="bold",
                           color="w", zorder=6, path_effects=stroke))
        return out

    def drop(artists):
        """Remove artists from the axes between layers.

        Args:
            artists: matplotlib artists to remove.
        """
        for a in artists:
            a.remove()

    dam = ax.plot(*dam_xy, marker="v", color="red", markersize=18,
                  markeredgecolor="w", markeredgewidth=1.6, zorder=6)
    dam.append(ax.annotate(dam_name, dam_xy, xytext=(16, 16),
                           textcoords="offset points", color="white", fontsize=17,
                           fontweight="bold", zorder=6, path_effects=stroke))
    bar = scale_bar()
    save(f"basemap_{slug}.png", "imagery + dam")

    if buildings is not None and len(buildings):
        dense = len(buildings) > 10_000
        pts = ax.plot(buildings[:, 0], buildings[:, 1], ls="", marker="o",
                      color=BUILDING_C, alpha=0.75 if dense else 0.95, zorder=5,
                      markersize=1.2 if dense else 7,
                      markeredgecolor="none" if dense else "black",
                      markeredgewidth=0 if dense else 0.8,
                      rasterized=True)
        leg = ax.legend(
            handles=[Line2D([], [], color=BUILDING_C, marker="o", ls="", ms=11,
                            mec="black", label=f"Settlements ({len(buildings):,})")],
            loc="upper right", fontsize=14, framealpha=0.85,
        )
        save(f"basemap_buildings_{slug}.png", f"{len(buildings):,} settlement points")
        drop(pts)
        leg.remove()

    if cropland is not None and cropland.any():
        crop_img = ax.imshow(np.where(cropland, 0.0, np.nan), extent=extent,
                             origin="upper", cmap=ListedColormap([CROPLAND_C]),
                             vmin=0, vmax=1, alpha=0.40, interpolation="nearest",
                             zorder=4)
        ha = cropland.sum() * DEM_RES_M**2 / 1e4
        leg = ax.legend(
            handles=[Line2D([], [], color=CROPLAND_C, lw=8,
                            label=f"Cropland — ESA WorldCover ({ha:,.0f} ha)")],
            loc="upper right", fontsize=14, framealpha=0.85,
        )
        save(f"basemap_cropland_{slug}.png", f"{ha:,.0f} ha cropland")
        crop_img.remove()
        leg.remove()

    drop(dam)
    ax.contour(xs, ys, corridor.astype(float), levels=[0.5],
               colors=[CORRIDOR_C], linewidths=2.0)
    ax.imshow(np.where(stream, 0.0, np.nan), extent=extent, origin="upper",
              cmap=ListedColormap([STREAM_C]), vmin=0, vmax=1, interpolation="nearest")
    ax.imshow(np.where(stem, 0.0, np.nan), extent=extent, origin="upper",
              cmap=ListedColormap([STEM_C]), vmin=0, vmax=1, interpolation="nearest")

    ax.plot(*dam_xy, marker="o", color="none", markersize=16, markeredgecolor="yellow",
            markeredgewidth=2, zorder=6)
    ax.plot(*snap_xy, marker="v", color="red", markersize=18, markeredgecolor="w",
            markeredgewidth=1.6, zorder=6)
    ax.annotate(dam_name, snap_xy, xytext=(16, 16), textcoords="offset points",
                color="white", fontsize=17, fontweight="bold", zorder=6,
                path_effects=stroke)
    ax.legend(
        handles=[
            Line2D([], [], color=STREAM_C, lw=3, label="Recognised streams (30 m = 1 cell)"),
            Line2D([], [], color=STEM_C, lw=3, label="Main stem downstream of dam"),
            Line2D([], [], color=CORRIDOR_C, lw=2, label="Floodplain corridor"),
            Line2D([], [], color="red", marker="v", ls="", ms=12, mec="w",
                   label=f"{dam_name} (snapped to channel)"),
            Line2D([], [], color="yellow", marker="o", ls="", ms=11, mfc="none",
                   mew=2, label="KML dam coordinate"),
        ],
        loc="upper right", fontsize=14, framealpha=0.85,
    )
    save(f"basemap_with_stream_{slug}.png",
         f"{w * scale}x{h * scale} px, {w * DEM_RES_M / 1000:.0f}x{h * DEM_RES_M / 1000:.0f} km")
    plt.close(fig)


def main():
    """Prepare the terrain and render the map images."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--upstream-area", type=float, default=5.0,
                    help="km2 draining through a cell before it counts as stream")
    ap.add_argument("--reach", type=float, default=20.0, help="km of main stem to trace")
    ap.add_argument("--corridor", type=float, default=3.0, help="corridor half-width, km")
    ap.add_argument("--no-basemap", action="store_true", help="skip satellite tiles")
    ap.add_argument("--buildings", choices=["google", "none"], default="google",
                    help="settlement source; 'google' needs the extract from "
                         "terrain.extract_buildings")
    ap.add_argument("--burn-osm", action="store_true",
                    help="carve OSM river centerlines into the DEM before routing")
    ap.add_argument("--burn-depth", type=float, default=5.0,
                    help="metres to carve when --burn-osm is set")
    ap.add_argument("--snap-window", type=float, default=2000.0,
                    help="metres to search for a channel to snap the dam onto")
    ap.add_argument("--cmap", default="cividis",
                    help="height map colormap: cividis/viridis (perceptually "
                         "uniform), or terrain/gist_earth for the classic look")
    ap.add_argument("--zoom", type=int, default=13,
                    help="tile zoom level: 12~35 m/px, 13~18, 14~9, 15~4 (bigger = slower)")
    ap.add_argument("--scale", type=int, default=2,
                    help="canvas supersampling: pixels per DEM cell")
    args = ap.parse_args()

    dam_name, lat, lon = load_dam()
    crs = utm_epsg(lat, lon)
    print(f"Dam        : {dam_name} @ {lat:.4f}N {lon:.4f}E  ->  {crs}")

    dem = load_dem(lat, lon, crs)
    z = dem.values.astype("float64")
    z[z <= -1000] = np.nan
    transform = dem.rio.transform()
    print(f"DEM        : {z.shape[1]}x{z.shape[0]} cells, "
          f"elevation {np.nanmin(z):.0f}–{np.nanmax(z):.0f} m")

    p = gpd.GeoSeries(gpd.points_from_xy([lon], [lat]), crs="EPSG:4326").to_crs(crs)
    dam_xy = (float(p.x.iloc[0]), float(p.y.iloc[0]))

    t = prepare_terrain(
        z, transform, crs, lat, lon, dam_xy,
        burn_osm=args.burn_osm, burn_depth=args.burn_depth,
        upstream_area_km2=args.upstream_area, reach_km=args.reach,
        corridor_m=args.corridor * 1000, snap_window_m=args.snap_window,
    )
    pts = load_buildings(args.buildings, lat, lon, crs, dist_m=int(args.reach * 1000))

    render_height(z, transform, dam_xy, dam_name, scale=args.scale, cmap=args.cmap)

    crop_mask = load_cropland(lat, lon, crs, z.shape, transform)

    render(z, t.stream, t.stem, t.corridor, transform, crs, dam_xy, t.snap_xy,
           dam_name, lat, lon, basemap=not args.no_basemap,
           scale=args.scale, zoom=args.zoom, buildings=pts, cropland=crop_mask)


if __name__ == "__main__":
    main()
