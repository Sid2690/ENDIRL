# HydroGraphNet (standalone)

Physics-informed GNN flood surrogate (MeshGraphKAN: MeshGraphNet with a
Kolmogorov-Arnold node encoder) that predicts per-node water depth and volume
changes autoregressively.

Source: NVIDIA PhysicsNeMo, `examples/weather/flood_modeling/hydrographnet`
(https://github.com/NVIDIA/physicsnemo/tree/main/examples/weather/flood_modeling/hydrographnet),
Apache-2.0. Paper: Taghizadeh et al. 2025, https://doi.org/10.1111/mice.13484

## What is vendored / changed

| file              | origin                                                    |
|-------------------|-----------------------------------------------------------|
| `model.py`        | MeshGraphKAN + the layers it uses, condensed from `physicsnemo/models/meshgraphnet` and `physicsnemo/nn/module` (no physicsnemo import) |
| `train.py`        | example `train.py`; single process, inline checkpointing/logging, wandb optional |
| `inference.py`    | example `inference.py`; rollout + GIF animations          |
| `utils.py`        | example `utils.py` unchanged (physics continuity loss)    |
| `conf/config.yaml`| example config unchanged                                  |

Not included: the `physicsnemo` library itself and `HydroGraphDataset`
(the White River / Zenodo dataset loader). `load_dataset()` in `train.py`
and `load_test_dataset()` in `inference.py` are stubs documenting the sample
format they must return.

Model differences from upstream: plain `nn.LayerNorm` (no Transformer Engine),
no nvFuser `recompute_activation`, native torch scatter instead of
`torch_scatter`. Parameter names match upstream, so upstream state dicts load.

## Run

```bash
cd src/hydrographnet
python train.py        # Hydra reads conf/config.yaml
python inference.py
```

The RL env uses the trained Aji-IV models through `damrl.flood_gnn`
(`flood.model: hgn` in `config.yaml`).
