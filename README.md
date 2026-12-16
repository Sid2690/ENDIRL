# DamRL

Reinforcement learning for reservoir operation at the Aji-IV dam (Gujarat, India).
Every hour the agent chooses how much water to release. It has to keep enough
stored, meet downstream demand, stay below the full reservoir level, and avoid
flooding cropland and buildings downstream.

## Setup

Needs [uv](https://docs.astral.sh/uv/). Python 3.12 is pinned in `.python-version`.

```bash
uv sync
uv run pytest   # checks that the env is ready to train
```

Windows and Linux get the CUDA 12.8 build of PyTorch (a large download); macOS
gets the standard one. The data needed for training is in the repo.

## Run

```bash
# train (SAC, 8 envs, 500k steps by default; see config.yaml)
uv run python scripts/train.py
uv run python scripts/train.py --algo ppo --timesteps 1000000 --eval-every 50000 --subproc

# watch
uv run tensorboard --logdir runs

# score a model against the baselines, on held-out and out-of-distribution years
uv run python scripts/evaluate.py --model runs/sac_seed0_500k/best_model
uv run python scripts/evaluate.py              # baselines only
```

Runs are saved to `runs/<algo>_seed<seed>_<steps>/`.

## Environment

`DamEnv` in `src/damrl/dam_env.py`, a Gymnasium env.

| | |
|---|---|
| Step / episode | 1 hour / 54 hours, starting at a random time of year |
| Action | One number in [0, 1]. Release = action^6 × gate capacity, limited by the water available |
| Observation (21) | Level, last 7 days of rain, weekly rain outlook (3), date (2), last 7 actions, share of weekly demand still owed |
| Reward | `supply` + `demand` + `danger` + `flood` + `catastrophic`, plus a bonus for water left at the end |
| Ends early | Water reaches the dam crest |
| Weather | Synthetic years from `wgen/output/`, split into hourly rain using ERA5 |

All settings are in `config.yaml`. Values marked `(!)` there do not come from the
dam's data sheet and need checking.

### Flood models (`flood.model`)

- **`surface`** (default): lookup table in `data/flood_surface.npz`, built offline
  from HEC-RAS 2D runs. Fast; HEC-RAS is not needed.
- **`hgn`**: HydroGraphNet, a graph neural network that predicts depth across the
  floodplain. It needs two things that are not in this repo: the mesh files listed
  in [`data/hgn/README.md`](data/hgn/README.md), and the trained weights in
  `../aji4_best_checkpoints`. So far it has only been tested on a synthetic mesh.

## Layout

```
config.yaml           all settings
scripts/train.py      training
scripts/evaluate.py   scoring against baselines
scripts/              also data download and building extraction
src/damrl/            env, reservoir, gates, reward, flood models, baselines
src/hydrographnet/    HydroGraphNet, adapted from NVIDIA PhysicsNeMo (Apache-2.0)
src/terrain/          DEM, land cover, buildings and stream preparation
src/analysis/         plots
tests/                env checks, run with pytest
notebooks/            data exploration
wgen/                 R weather generator and the synthetic years it made
data/                 inputs
```

## Data

| File | Used for |
|---|---|
| `Aji-4 Storage-Elevation Curve.csv` | level ↔ storage |
| `flood_surface.npz` | `surface` flood model |
| `era5_hourly_aji_iv.csv` | hourly rain patterns, observed years |
| `wgen/output/*.csv` | training and test years |
| `aji4_20yr_hourly_inflow_hydrograph.csv` | rain vs inflow analysis |
| `cropland_mask.npy`, `buildings_google.npy` | damage lookup for `hgn` |
| `landcover.npy`, `osm_waterway_mask.npy`, `dam.kml` | terrain preparation |

Left out because of size:

- `data/dem_glo30_utm.tif` (18 MB): downloaded by `uv run python -m terrain.terrain_prep`.
  Also needed the first time `hgn` runs.
- `data/buildings_google_aji_iv.csv` (69 MB): made by `scripts/extract_buildings.py`
  from Google Open Buildings tile 395. Only needed to rebuild `buildings_google.npy`.

## Known issues

- `vecnormalize.pkl` is saved only when training finishes. If a run is stopped
  early, `evaluate.py` scores `best_model` on unnormalised observations and the
  result is not meaningful.
- `episode/*` values in TensorBoard mix data from parallel envs. Use
  `reservoir/*`, `reward_terms/*` and `rollout/*` instead.
- Rain-to-inflow is a simple coefficient (`inflow.mcm_per_mm`), not a calibrated
  runoff model. It is the largest uncertainty in the env.
