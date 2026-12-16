# SPDX-FileCopyrightText: Copyright (c) 2023 - 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""HydroGraphNet training (adapted from the PhysicsNeMo example).

Changes from upstream: no physicsnemo dependency (model from ./model.py,
checkpointing and logging inline), single process (no DistributedManager/DDP),
wandb optional, and no bundled dataset -- plug ours in at ``load_dataset``.
"""

import glob
import logging
import os
import time

import hydra
import torch
import torch.nn as nn
import torch_geometric as pyg

from hydra.utils import to_absolute_path
from omegaconf import DictConfig

from torch_geometric.loader import DataLoader as PyGDataLoader

from torch.amp import GradScaler, autocast

from model import MeshGraphKAN
from utils import compute_physics_loss

logger = logging.getLogger("hydrographnet")


def load_dataset(cfg: DictConfig, return_physics: bool):
    """Training dataset, to be implemented for our domain.

    Each item must be a ``torch_geometric.data.Data`` with
      x          (N_nodes, num_input_features)  12 static columns, then
                                                n_time_steps depths, then
                                                n_time_steps volumes
      edge_attr  (N_edges, num_edge_features)
      edge_index (2, N_edges)
      y          (N_nodes, 2)                   next-step depth / volume deltas
    or, when ``return_physics`` is True, a tuple ``(data, physics_dict)`` with
    the scalar keys read by ``utils.compute_physics_loss``.

    Args:
        cfg: Hydra config, with the data paths and window sizes.
        return_physics: also return the physics scalars for each item.

    Raises:
        NotImplementedError: always, until a dataset is plugged in.
    """
    raise NotImplementedError(
        "No dataset bundled: implement load_dataset() for the Aji floodplain mesh"
    )


def collate_fn(batch):
    """Batch graphs, with or without their physics scalars.

    Args:
        batch: list of graphs, or of (graph, physics_dict) tuples.

    Returns:
        The batched graph, or a tuple of it and a dict of float tensors holding
        one value per graph.
    """
    if isinstance(batch[0], tuple):
        graphs, physics_list = zip(*batch)
        batched_graph = pyg.data.Batch.from_data_list(graphs)
        physics_data = {}
        for key in physics_list[0].keys():
            physics_data[key] = torch.tensor(
                [d[key] for d in physics_list], dtype=torch.float
            )
        return batched_graph, physics_data
    else:
        return pyg.data.Batch.from_data_list(batch)


def save_checkpoint(path, model, optimizer, scheduler, scaler, epoch):
    """Write the full training state for an epoch to checkpoint.<epoch>.pt.

    Args:
        path: checkpoint folder, created if missing.
        model: model to save.
        optimizer: optimizer to save.
        scheduler: learning rate scheduler to save.
        scaler: AMP gradient scaler to save.
        epoch: epoch just finished, used in the filename.
    """
    os.makedirs(path, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
        },
        os.path.join(path, f"checkpoint.{epoch}.pt"),
    )


def load_checkpoint(path, model, optimizer=None, scheduler=None, scaler=None,
                    device="cpu"):
    """Restore the latest checkpoint in a folder, in place.

    Args:
        path: checkpoint folder.
        model: model to load the weights into.
        optimizer: optimizer to restore, or None to skip it.
        scheduler: learning rate scheduler to restore, or None to skip it.
        scaler: AMP gradient scaler to restore, or None to skip it.
        device: where to load the tensors.

    Returns:
        The epoch to resume from; 0 when no checkpoint exists, in which case
        the model keeps its current weights.
    """
    files = glob.glob(os.path.join(path, "checkpoint.*.pt"))
    if not files:
        return 0
    latest = max(files, key=lambda f: int(f.rsplit(".", 2)[-2]))
    state = torch.load(latest, map_location=device)
    model.load_state_dict(state["model"])
    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(state["scheduler"])
    if scaler is not None:
        scaler.load_state_dict(state["scaler"])
    return state["epoch"] + 1


class MGNTrainer:
    def __init__(self, cfg: DictConfig, wandb=None):
        """Build the data loader, model and optimizer, then resume if possible.

        Args:
            cfg: Hydra config from conf/config.yaml.
            wandb: initialised wandb module, or None when logging is off.

        Raises:
            ValueError: if the config asks for recompute_activation or jit, which
                this version does not support.
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.amp = cfg.amp
        self.noise_type = cfg.noise_type

        self.use_physics_loss = cfg.get("use_physics_loss", False)
        self.delta_t = cfg.get("delta_t", 1200.0)
        self.physics_loss_weight = cfg.get("physics_loss_weight", 1.0)

        if cfg.recompute_activation:
            raise ValueError(
                "recompute_activation needs nvFuser and is not supported here"
            )

        logger.info("Initializing dataset...")
        dataset = load_dataset(cfg, return_physics=self.use_physics_loss)
        self.dataloader = PyGDataLoader(
            dataset,
            batch_size=cfg.batch_size,
            shuffle=True,
            drop_last=True,
            pin_memory=True,
            num_workers=cfg.num_dataloader_workers,
            collate_fn=collate_fn,
        )
        logger.info("Dataset and dataloader initialization complete.")

        logger.info("Instantiating MeshGraphKAN model...")
        self.model = MeshGraphKAN(
            cfg.num_input_features,
            cfg.num_edge_features,
            cfg.num_output_features,
            mlp_activation_fn="relu",
            do_concat_trick=cfg.do_concat_trick,
            num_processor_checkpoint_segments=cfg.num_processor_checkpoint_segments,
        )
        if cfg.jit:
            raise ValueError("MeshGraphKAN is not yet JIT-compatible.")
        self.model = self.model.to(self.device)
        logger.info("Model instantiated successfully.")

        if cfg.watch_model and wandb is not None:
            wandb.watch(self.model)

        self.model.train()
        self.criterion = nn.MSELoss()
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=cfg.lr,
            fused=torch.cuda.is_available(),
        )
        logger.info(f"Using optimizer: {self.optimizer.__class__.__name__}")

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lr_lambda=lambda epoch: cfg.lr_decay_rate**epoch
        )
        self.scaler = GradScaler()

        logger.info("Loading checkpoint if available...")
        self.epoch_init = load_checkpoint(
            to_absolute_path(cfg.ckpt_path),
            self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            device=self.device,
        )
        logger.info(f"Checkpoint loaded. Starting training from epoch {self.epoch_init}.")

    def train(self, batch):
        """Run one optimisation step.

        The scheduler also steps here, so the learning rate decays per batch rather
        than per epoch.

        Args:
            batch: batched graph, or a (graph, physics_data) tuple when the physics
                loss is on.

        Returns:
            Tuple of the total loss and a dict of its parts.
        """
        if self.use_physics_loss:
            graph, physics_data = batch
        else:
            graph = batch
            physics_data = None
        graph = graph.to(self.device)
        if physics_data is not None:
            physics_data = {k: v.to(self.device) for k, v in physics_data.items()}
        self.optimizer.zero_grad()
        loss, loss_dict = self.forward(graph, physics_data)
        self.backward(loss)
        self.scheduler.step()
        return loss, loss_dict

    def forward(self, graph, physics_data):
        """Compute the training loss.

        With "pushforward" noise the loss adds a stability term, scored on a second
        prediction made from the model's own first one. This needs three depth and
        volume steps in graph.x, one more than the model's window. Any other noise
        type uses the plain one-step MSE.

        Args:
            graph: batched graph with x, edge_attr, edge_index and y.
            physics_data: dict of per-graph scalars, or None to skip the physics
                loss.

        Returns:
            Tuple of the total loss and a dict of its parts. "total_loss" in the
            dict leaves out the physics loss, which has its own entry.
        """
        if self.noise_type == "pushforward":
            with autocast(device_type=self.device.type, enabled=self.amp):
                X = graph.x
                n_static = 12  # static columns, fixed by the dataset layout
                n_time = (X.shape[1] - n_static) // 2
                static_part = X[:, :n_static]
                water_depth_full = X[:, n_static : n_static + n_time]
                volume_full = X[:, n_static + n_time : n_static + 2 * n_time]
                # one-step branch: predict from the latest window, dropping the oldest step
                water_depth_window_one = water_depth_full[:, 1:]
                volume_window_one = volume_full[:, 1:]
                X_one = torch.cat(
                    [static_part, water_depth_window_one, volume_window_one], dim=1
                )
                pred_one = self.model(X_one, graph.edge_attr, graph)
                one_step_loss = self.criterion(pred_one, graph.y)

                # stability branch: predict from the earlier window, then feed that
                # prediction back in, so the model learns to correct its own error.
                # the slices below assume n_time == 3
                water_depth_window_stab = water_depth_full[:, : n_time - 1]
                volume_window_stab = volume_full[:, : n_time - 1]
                X_stab = torch.cat(
                    [static_part, water_depth_window_stab, volume_window_stab], dim=1
                )
                pred_stab = self.model(X_stab, graph.edge_attr, graph)
                pred_stab_detached = pred_stab.detach()
                water_depth_updated = torch.cat(
                    [
                        water_depth_full[:, 1:2],
                        water_depth_full[:, 1:2] + pred_stab_detached[:, 0:1],
                    ],
                    dim=1,
                )
                volume_updated = torch.cat(
                    [
                        volume_full[:, 1:2],
                        volume_full[:, 1:2] + pred_stab_detached[:, 1:2],
                    ],
                    dim=1,
                )
                X_stab_updated = torch.cat(
                    [static_part, water_depth_updated, volume_updated], dim=1
                )
                pred_stab2 = self.model(X_stab_updated, graph.edge_attr, graph)
                stability_loss = self.criterion(pred_stab2, graph.y)

                loss = one_step_loss + stability_loss
                loss_dict = {
                    "total_loss": loss,
                    "loss_one": one_step_loss,
                    "loss_stability": stability_loss,
                }
                if self.use_physics_loss and physics_data is not None:
                    phy_loss = compute_physics_loss(
                        pred_one, physics_data, graph, delta_t=self.delta_t
                    )
                    loss = loss + self.physics_loss_weight * phy_loss
                    loss_dict["physics_loss"] = phy_loss
            return loss, loss_dict
        else:
            with autocast(device_type=self.device.type, enabled=self.amp):
                pred = self.model(graph.x, graph.edge_attr, graph)
                mse_loss = self.criterion(pred, graph.y)
                loss = mse_loss
                loss_dict = {"total_loss": loss, "mse_loss": mse_loss}
                if self.use_physics_loss and physics_data is not None:
                    phy_loss = compute_physics_loss(
                        pred, physics_data, graph, delta_t=self.delta_t
                    )
                    loss = loss + self.physics_loss_weight * phy_loss
                    loss_dict["physics_loss"] = phy_loss
            return loss, loss_dict

    def backward(self, loss):
        """Backpropagate and update the weights, scaling the loss when AMP is on.

        Args:
            loss: scalar loss to minimise.
        """
        if self.amp:
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            self.optimizer.step()


@hydra.main(version_base="1.3", config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    """Train for the configured number of epochs, saving a checkpoint after each.

    Args:
        cfg: config supplied by Hydra.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    wandb = None
    if cfg.wandb_mode != "disabled":
        import wandb

        wandb.init(project="HydroGraphNet", mode=cfg.wandb_mode)
    logger.info(f"Starting training process with configuration: {cfg}")
    trainer = MGNTrainer(cfg, wandb)
    logger.info("Beginning training loop...")
    start_time = time.time()

    for epoch in range(trainer.epoch_init, cfg.epochs):
        epoch_loss = 0.0
        num_batches = 0
        for batch in trainer.dataloader:
            loss, loss_dict = trainer.train(batch)
            epoch_loss += loss.detach().item()
            num_batches += 1

        avg_loss = epoch_loss / num_batches if num_batches > 0 else float("inf")
        logger.info(f"Epoch {epoch} completed. Average Loss: {avg_loss:.4e}")

        if wandb is not None:
            wandb.log(
                {
                    "total_loss": loss_dict["total_loss"].detach().cpu(),
                    "loss_one": loss_dict.get("loss_one", torch.tensor(0.0)).detach().cpu(),
                    "loss_stability": loss_dict.get("loss_stability", torch.tensor(0.0))
                    .detach()
                    .cpu(),
                    "physics_loss": loss_dict.get("physics_loss", torch.tensor(0.0))
                    .detach()
                    .cpu(),
                    "epoch": epoch,
                }
            )

        save_checkpoint(
            to_absolute_path(cfg.ckpt_path),
            trainer.model,
            trainer.optimizer,
            trainer.scheduler,
            trainer.scaler,
            epoch,
        )
        logger.info(f"Checkpoint saved at epoch {epoch}.")

        elapsed = time.time() - start_time
        logger.info(f"Epoch {epoch} duration: {elapsed:.2f} seconds.")
        start_time = time.time()

    logger.info("Training completed successfully.")


if __name__ == "__main__":
    main()
