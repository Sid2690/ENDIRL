# HydroGraphNet mesh inputs (flood.model: hgn)

Drop the per-cell static files the Aji-IV HydroGraphNet models were trained on
here: tab-separated text, one row per mesh cell, all in the training cell order.

| file | content |
|---|---|
| `M80_XY.txt` | cell centre x, y (EPSG:32642, m) |
| `M80_CA.txt` | cell area (m2) |
| `M80_CE.txt` | elevation (m) |
| `M80_CS.txt` | slope |
| `M80_A.txt`  | aspect |
| `M80_CU.txt` | curvature |
| `M80_N.txt`  | Manning's n |
| `M80_FA.txt` | flow accumulation |
| `M80_IP.txt` | infiltration |

The prefix is `flood.hgn.prefix` in `config.yaml`. The norm stats and networks
are read from `flood.hgn.checkpoint_dir` (`../aji4_best_checkpoints`).
`M80_damage_cache.npz` (cropland / buildings per cell) is generated here on
first use from `data/cropland_mask.npy` and `data/buildings_google.npy`.
