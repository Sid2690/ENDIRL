"""Downstream flood model driven by HydroGraphNet (MeshGraphKAN).

The trained Aji-IV networks (one per gate setting) forecast per-cell water depth
and volume on the floodplain mesh in 30-minute steps, given the dam release.
The env rolls them forward with its own release, so the floodplain state is set
by the RL scenario -- no hydraulic model is involved at any point.

Inputs are assembled exactly as PhysicsNeMo's HydroGraphDataset does with its
default settings (16 node features, k=4 nearest-neighbour graph, 3 edge
features), from the per-cell static files and the training norm stats:

    node x = [xy(2), area, elevation, slope, aspect, curvature, manning,
              flow_accum, infiltration, inflow, precipitation,
              depth(t-1), depth(t), volume(t-1), volume(t)]      (normalised)
    output = normalised change of depth and volume over one step

Like the dataset, the inflow feature is the one at the oldest step of the
history window. Each env step (1 h) runs ``hours * 60 / dt_minutes`` model steps
at a constant release. Damage is read off the forecast depth: cropland and
buildings in cells deeper than ``depth_threshold_m``.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial import cKDTree

from damrl.config import DATA_DIR, REPO_ROOT

STATIC_FILES = {           # dataset key -> file suffix
    "xy_coords": "XY",
    "area": "CA",
    "elevation": "CE",
    "slope": "CS",
    "aspect": "A",
    "curvature": "CU",
    "manning": "N",
    "flow_accum": "FA",
    "infiltration": "IP",
}
EPS = 1e-8                 # as HydroGraphDataset.normalize
MAX_BUILDING_SNAP_M = 200.0

# tiff tags holding the DEM's grid placement, read with PIL to avoid rasterio
TAG_PIXEL_SCALE = 33550
TAG_TIEPOINT = 33922


def _path(p: str | Path) -> Path:
    """Resolve a path against the repo root.

    Args:
        p: absolute path, or one relative to the repo root.

    Returns:
        Absolute path.
    """
    p = Path(p)
    return p if p.is_absolute() else (REPO_ROOT / p).resolve()


def _norm(x, stats):
    """Standardise values with the training statistics.

    Args:
        x: value or array to scale.
        stats: mapping with "mean" and "std".

    Returns:
        Normalised value or array.
    """
    return (x - np.asarray(stats["mean"])) / (np.asarray(stats["std"]) + EPS)


def dem_transform(dem_tif: Path):
    """Read the grid placement of a north-up GeoTIFF.

    Args:
        dem_tif: path to the GeoTIFF.

    Returns:
        Tuple of the x and y of the top-left corner, the pixel width and height,
        and the (rows, cols) shape, in the raster's CRS units.
    """
    from PIL import Image

    im = Image.open(dem_tif)
    cols, rows = im.size
    sx, sy = im.tag_v2[TAG_PIXEL_SCALE][:2]
    i, j, _k, x, y, _z = im.tag_v2[TAG_TIEPOINT][:6]
    return float(x - i * sx), float(y + j * sy), float(sx), float(sy), (rows, cols)


def damage_tables(xy: np.ndarray, data_dir: Path = DATA_DIR):
    """Per-cell cropland flag and building count for the GNN mesh.

    Cropland: the 30 m cropland pixel under the cell centre (same EPSG:32642
    grid as the DEM). Buildings: each footprint centroid snapped to its nearest
    cell centre, dropped beyond 200 m (off the mesh).

    Args:
        xy: cell centres (n, 2), metres, EPSG:32642.
        data_dir: folder holding the DEM, cropland mask and building centroids.

    Returns:
        Tuple of a bool cropland flag (n,) and an int building count (n,).
    """
    ox, oy, sx, sy, (rows, cols) = dem_transform(data_dir / "dem_glo30_utm.tif")
    cropland = np.load(data_dir / "cropland_mask.npy")
    col = ((xy[:, 0] - ox) / sx).astype(np.int64)
    row = ((oy - xy[:, 1]) / sy).astype(np.int64)
    inside = (row >= 0) & (row < rows) & (col >= 0) & (col < cols)
    is_crop = np.zeros(len(xy), dtype=bool)
    is_crop[inside] = cropland[row[inside], col[inside]]

    buildings = np.load(data_dir / "buildings_google.npy")
    dist, idx = cKDTree(xy).query(buildings, distance_upper_bound=MAX_BUILDING_SNAP_M)
    hit = np.isfinite(dist)
    n_buildings = np.bincount(idx[hit], minlength=len(xy)).astype(np.int32)
    return is_crop, n_buildings


class FloodGNN:
    """Floodplain state rolled forward by the HydroGraphNet models."""

    def __init__(self, cfg: dict):
        """Load the mesh, build the graph and load the networks.

        Args:
            cfg: the ``flood.hgn`` mapping from config.yaml.

        Raises:
            FileNotFoundError: if mesh files, norm stats or checkpoints are missing.
        """
        from hydrographnet.model import load_mdlus

        self.n_hist = int(cfg.get("n_time_steps", 2))
        self.dt_s = float(cfg.get("dt_minutes", 30)) * 60.0
        self.depth_threshold = float(cfg.get("depth_threshold_m", 1.0))
        self.warmup_hours = float(cfg.get("warmup_hours", 0.0))
        self.group_gates = [int(g) for g in cfg.get("group_gates", [25, 50])]
        dev = cfg.get("device", "auto")
        if dev == "auto":
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(dev)
        self.bf16 = bool(cfg.get("bf16", False)) and self.device.type == "cuda"
        torch.set_num_threads(int(cfg.get("torch_threads", 1)))

        data_dir = _path(cfg.get("data_dir", "data/hgn"))
        ckpt_dir = _path(cfg["checkpoint_dir"])
        prefix = cfg.get("prefix", "M80")

        # norm stats: next to the mesh files if present, else with the checkpoints
        stats = {}
        for name in ("static_norm_stats.json", "dynamic_norm_stats.json"):
            p = data_dir / name if (data_dir / name).is_file() else ckpt_dir / name
            if not p.is_file():
                raise FileNotFoundError(f"{name} not found in {data_dir} or {ckpt_dir}")
            stats[name] = json.loads(p.read_text())
        s_stats = stats["static_norm_stats.json"]
        self.d_stats = stats["dynamic_norm_stats.json"]

        # -- static per-cell inputs ------------------------------------------
        missing = [f"{prefix}_{suf}.txt" for suf in STATIC_FILES.values()
                   if not (data_dir / f"{prefix}_{suf}.txt").is_file()]
        if missing:
            raise FileNotFoundError(
                f"HydroGraphNet mesh files missing from {data_dir}: {', '.join(missing)}"
            )
        raw = {}
        for key, suf in STATIC_FILES.items():
            raw[key] = np.loadtxt(data_dir / f"{prefix}_{suf}.txt", delimiter="\t")
        xy = raw["xy_coords"].reshape(-1, 2)
        n = len(xy)
        static = [_norm(xy, s_stats["xy_coords"])]
        for key in list(STATIC_FILES)[1:]:
            col = raw[key][:n].reshape(-1, 1)
            static.append(_norm(col, s_stats[key]))
        self.n_nodes = n
        self.cell_area_m2 = raw["area"][:n].astype(np.float64)

        # -- graph: k nearest cell centres, on the normalised coordinates ----
        xy_n = static[0]
        k = int(cfg.get("k_neighbors", 4))
        _, nbrs = cKDTree(xy_n).query(xy_n, k=k + 1)
        src = np.repeat(np.arange(n), k + 1)
        dst = nbrs.reshape(-1)
        keep = dst != src
        edge_index = np.vstack([src[keep], dst[keep]])
        rel = xy_n[edge_index[0]] - xy_n[edge_index[1]]
        dist = np.linalg.norm(rel, axis=1)
        rel = (rel - rel.mean(0)) / (rel.std(0) + EPS)
        dist = (dist - dist.mean()) / (dist.std() + EPS)
        edge_attr = np.hstack([rel, dist[:, None]])

        t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=self.device)  # noqa: E731
        self.static_x = t(np.hstack(static))                       # (n, 10)
        self.edge_attr = t(edge_attr)
        self.graph = SimpleNamespace(
            edge_index=torch.as_tensor(edge_index, dtype=torch.long, device=self.device))
        # precipitation is not a forcing here (zero, as in all training floods)
        self.precip_n = float(_norm(0.0, self.d_stats["precipitation"]))

        # -- damage lookup, cached next to the mesh ---------------------------
        cache = data_dir / f"{prefix}_damage_cache.npz"
        if cache.is_file():
            d = np.load(cache)
            self.is_crop, self.n_buildings = d["is_crop"], d["n_buildings"]
        else:
            self.is_crop, self.n_buildings = damage_tables(xy)
            np.savez_compressed(cache, is_crop=self.is_crop, n_buildings=self.n_buildings)
        self.crop_area_m2 = np.where(self.is_crop, self.cell_area_m2, 0.0)

        # -- networks, one per gate setting ------------------------------------
        self.model_names = list(cfg["models"])
        self.models = {}
        for name, rel_path in cfg["models"].items():
            p = ckpt_dir / rel_path
            if not p.is_file():
                raise FileNotFoundError(f"HydroGraphNet checkpoint not found: {p}")
            self.models[name] = load_mdlus(p, device=self.device, concat_trick=True)

        self.reset()

    # -- state ------------------------------------------------------------------

    def reset(self, release_m3s: float = 0.0, n_gates_open: int = 0) -> None:
        """Start from a dry floodplain, spun up at the opening release.

        Args:
            release_m3s: the release the episode opens with, m3/s.
            n_gates_open: gates passing it, which picks the network.
        """
        dry_d = float(_norm(0.0, self.d_stats["water_depth"]))
        dry_v = float(_norm(0.0, self.d_stats["volume"]))
        q_n = self._q_norm(release_m3s)
        n, h = self.n_nodes, self.n_hist
        self.depth_n = torch.full((n, h), dry_d, device=self.device)
        self.volume_n = torch.full((n, h), dry_v, device=self.device)
        self.inflow_n = [q_n] * h          # aligned with the history window
        self.model_name = self.select_model(n_gates_open)
        if self.warmup_hours > 0 and release_m3s > 0:
            self.step(release_m3s, self.warmup_hours, n_gates_open)

    def _q_norm(self, q_m3s: float) -> float:
        """Normalise a release with the training inflow statistics.

        Args:
            q_m3s: release in m3/s.

        Returns:
            Normalised release.
        """
        return float(_norm(q_m3s, self.d_stats["inflow_hydrograph"]))

    def select_model(self, n_gates_open: int) -> str:
        """Pick the network trained for this many open gates.

        Gate groups fill in order, so the count alone decides which one applies.

        Args:
            n_gates_open: number of gates passing water.

        Returns:
            Network name; the last one when the count is above every group limit.
        """
        for name, limit in zip(self.model_names, self.group_gates):
            if n_gates_open <= limit:
                return name
        return self.model_names[-1]

    @torch.no_grad()
    def _advance(self, model, q_n: float) -> None:
        """Run one model step (dt_minutes) at a constant release.

        Args:
            model: network to run.
            q_n: normalised release. It joins the end of the inflow history, so the
                model first sees it once the older entries have passed.
        """
        n = self.n_nodes
        forcing = torch.tensor([self.inflow_n[0], self.precip_n], device=self.device)
        x = torch.cat([self.static_x, forcing.expand(n, 2), self.depth_n, self.volume_n], dim=1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16):
            delta = model(x, self.edge_attr, self.graph).float()
        new_d = self.depth_n[:, -1:] + delta[:, 0:1]
        new_v = self.volume_n[:, -1:] + delta[:, 1:2]
        self.depth_n = torch.cat([self.depth_n[:, 1:], new_d], dim=1)
        self.volume_n = torch.cat([self.volume_n[:, 1:], new_v], dim=1)
        self.inflow_n = self.inflow_n[1:] + [q_n]

    def step(self, release_m3s: float, hours: float, n_gates_open: int) -> dict:
        """Roll the floodplain forward over one env step and read the damage.

        Args:
            release_m3s: total dam release over the step, m3/s.
            hours: env step length in hours.
            n_gates_open: gates passing the release, which picks the network.

        Returns:
            Dict of flooded cropland (ha), buildings flooded, max depth (m),
            floodplain water volume (Mm3) and the network used.
        """
        self.model_name = self.select_model(n_gates_open)
        model = self.models[self.model_name]
        q_n = self._q_norm(release_m3s)
        for _ in range(max(1, round(hours * 3600.0 / self.dt_s))):
            self._advance(model, q_n)
        return self.damage()

    def depth_m(self) -> np.ndarray:
        """Current water depth in every cell.

        Returns:
            Depth in m per cell, with negative predictions clipped to zero.
        """
        s = self.d_stats["water_depth"]
        d = self.depth_n[:, -1].cpu().numpy() * (s["std"] + EPS) + s["mean"]
        return np.clip(d, 0.0, None)

    def volume_m3(self) -> np.ndarray:
        """Current water volume in every cell.

        Returns:
            Volume in m3 per cell, with negative predictions clipped to zero.
        """
        s = self.d_stats["volume"]
        v = self.volume_n[:, -1].cpu().numpy() * (s["std"] + EPS) + s["mean"]
        return np.clip(v, 0.0, None)

    def damage(self) -> dict:
        """Cropland and buildings deeper than the threshold right now.

        Returns:
            Dict of flooded cropland (ha), buildings flooded, max depth (m),
            floodplain water volume (Mm3) and the network used.
        """
        depth = self.depth_m()
        wet = depth > self.depth_threshold
        return {
            "flooded_cropland_ha": float(self.crop_area_m2[wet].sum() / 1e4),
            "buildings_flooded": float(self.n_buildings[wet].sum()),
            "max_depth_m": float(depth.max()) if len(depth) else 0.0,
            "floodplain_V_Mm3": float(self.volume_m3().sum() / 1e6),
            "hgn_model": self.model_name,
        }
