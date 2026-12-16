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


"""Roll a trained MeshGraphKAN forward over test hydrographs and plot the error.

The model predicts one step at a time and is fed its own output, so errors build
up as they would in a real forecast. Each hydrograph gets a four-panel animation:
predicted depth, true depth, absolute error, and RMSE over time. A final plot
shows the mean RMSE across all hydrographs.

Adapted from the PhysicsNeMo example: no physicsnemo dependency (model from
./model.py, checkpoint loader from ./train.py) and no bundled dataset -- plug
ours in at ``load_test_dataset``.
"""

import os
import torch
import hydra
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from omegaconf import DictConfig, OmegaConf
from hydra.utils import to_absolute_path

from model import MeshGraphKAN
from train import load_checkpoint

from torch_geometric.utils import to_networkx


def load_test_dataset(cfg: DictConfig, rollout_length: int, n_time_steps: int):
    """Test dataset, to be implemented for our domain.

    Each item must be ``(data, rollout)``: a ``torch_geometric.data.Data`` with
    ``x`` / ``edge_attr`` / ``edge_index`` laid out as in training, and a dict
    of tensors ``inflow`` (rollout_length,), ``precipitation``
    (rollout_length,) and ``water_depth_gt`` (rollout_length, N_nodes).

    Args:
        cfg: Hydra config, with the test data path.
        rollout_length: number of future steps per hydrograph.
        n_time_steps: depth and volume steps in the input window.

    Raises:
        NotImplementedError: always, until a dataset is plugged in.
    """
    raise NotImplementedError(
        "No dataset bundled: implement load_test_dataset() for the Aji floodplain mesh"
    )


def create_animation(
    rollout_predictions,
    ground_truth,
    initial_graph,
    rmse_list,
    output_path,
    time_per_step=20 / 60,
):
    """Save a four-panel animation of one hydrograph rollout.

    Args:
        rollout_predictions: predicted depth per step, each (N_nodes,).
        ground_truth: true depth per step, each (N_nodes,).
        initial_graph: PyG graph supplying the edges; the first two columns of
            x are the node positions.
        rmse_list: RMSE at each rollout step.
        output_path: file to write, e.g. a GIF.
        time_per_step: length of a rollout step in hours.
    """
    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["font.size"] = 20

    # fixed colorbar axes, so redrawing a frame does not shrink the panels
    fig, axes = plt.subplots(2, 2, figsize=(30, 30))
    cax1 = fig.add_axes([0.05, 0.53, 0.02, 0.35])
    cax2 = fig.add_axes([0.95, 0.53, 0.02, 0.35])
    cax3 = fig.add_axes([0.05, 0.1, 0.02, 0.35])

    num_frames = len(rollout_predictions)
    init_node_feats = initial_graph.x
    pos = {
        i: (init_node_feats[i, 0].item(), init_node_feats[i, 1].item())
        for i in range(init_node_feats.shape[0])
    }

    # one color scale for both maps and all frames, so they can be compared
    all_vals = torch.cat(rollout_predictions + ground_truth)
    vmin_global = all_vals.min().item()
    vmax_global = all_vals.max().item()

    def update(frame):
        """Redraw all four panels for one step.

        Args:
            frame: index of the rollout step.
        """
        for ax in axes.flat:
            ax.clear()
        current_time = (frame + 1) * time_per_step

        # panel 1: prediction
        pred_vals = rollout_predictions[frame].cpu().numpy()
        g_pred = to_networkx(initial_graph)
        g_pred = g_pred.to_undirected()
        nodes_pred = nx.draw_networkx_nodes(
            g_pred,
            pos,
            node_color=pred_vals,
            node_size=250,
            cmap=plt.cm.viridis,
            ax=axes[0, 0],
            vmin=vmin_global,
            vmax=vmax_global,
            node_shape="s",
        )
        nx.draw_networkx_edges(g_pred, pos, alpha=0.5, ax=axes[0, 0])
        axes[0, 0].set_title(f"Time {current_time:.2f} Hours - Prediction", fontsize=24)
        fig.colorbar(nodes_pred, cax=cax1)

        # panel 2: ground truth
        gt_vals = ground_truth[frame].cpu().numpy()
        g_gt = to_networkx(initial_graph)
        g_gt = g_gt.to_undirected()
        nodes_gt = nx.draw_networkx_nodes(
            g_gt,
            pos,
            node_color=gt_vals,
            node_size=250,
            cmap=plt.cm.viridis,
            ax=axes[0, 1],
            vmin=vmin_global,
            vmax=vmax_global,
            node_shape="s",
        )
        nx.draw_networkx_edges(g_gt, pos, alpha=0.5, ax=axes[0, 1])
        axes[0, 1].set_title(
            f"Time {current_time:.2f} Hours - Ground Truth", fontsize=24
        )
        fig.colorbar(nodes_gt, cax=cax2)

        # panel 3: absolute error
        abs_error = torch.abs(rollout_predictions[frame] - ground_truth[frame])
        abs_vals = abs_error.cpu().numpy()
        g_error = to_networkx(initial_graph.cpu())
        g_error = g_error.to_undirected()
        nodes_error = nx.draw_networkx_nodes(
            g_error,
            pos,
            node_color=abs_vals,
            node_size=250,
            cmap=plt.cm.viridis,
            ax=axes[1, 0],
            vmin=vmin_global,
            vmax=vmax_global,
            node_shape="s",
        )
        nx.draw_networkx_edges(g_error, pos, alpha=0.5, ax=axes[1, 0])
        axes[1, 0].set_title(
            f"Time {current_time:.2f} Hours - Absolute Error", fontsize=24
        )
        fig.colorbar(nodes_error, cax=cax3)

        # panel 4: RMSE so far
        times = [(i + 1) * time_per_step for i in range(frame + 1)]
        axes[1, 1].plot(
            times,
            rmse_list[: frame + 1],
            label="Water Depth RMSE",
            color="b",
            linewidth=3,
        )
        axes[1, 1].set_title("RMSE Over Time", fontsize=24)
        axes[1, 1].set_xlabel("Time (Hours)", fontsize=24)
        axes[1, 1].set_ylabel("RMSE", fontsize=24)
        axes[1, 1].legend(fontsize=20)
        axes[1, 1].grid(True)

    ani = animation.FuncAnimation(fig, update, frames=num_frames, repeat=False)
    ani.save(output_path, writer="pillow", fps=2)
    plt.close(fig)
    print(f"Animation saved to {output_path}")


@hydra.main(version_base="1.3", config_path="conf", config_name="config")
def main(cfg: DictConfig):
    """Roll out every test hydrograph, then save the animations and show the RMSE.

    Args:
        cfg: config supplied by Hydra.
    """
    device = torch.device(
        cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu"
    )
    rollout_length = cfg.get(
        "num_test_time_steps", 10
    )
    n_time_steps = cfg.get("n_time_steps", 2)
    ckpt_path = cfg.get("ckpt_path")
    anim_output_dir = cfg.get("animation_output_dir", "animations")
    os.makedirs(anim_output_dir, exist_ok=True)

    print("Configuration:\n", OmegaConf.to_yaml(cfg))

    test_dataset = load_test_dataset(cfg, rollout_length, n_time_steps)
    print(f"Loaded test dataset with {len(test_dataset)} hydrographs.")

    num_input_features = cfg.get("num_input_features", 16)
    num_edge_features = cfg.get("num_edge_features", 3)
    num_output_features = cfg.get("num_output_features", 2)
    model = MeshGraphKAN(num_input_features, num_edge_features, num_output_features)
    model.to(device)

    epoch_loaded = load_checkpoint(to_absolute_path(ckpt_path), model, device=device)
    print(f"Checkpoint loaded (resume epoch {epoch_loaded})")
    model.eval()

    all_rmse_all = []

    for idx in range(len(test_dataset)):
        g, rollout_data = test_dataset[idx]
        g = g.to(device)
        edge_features = g.edge_attr.to(device)
        X_current = g.x.to(device)  # (num_nodes, 16)
        num_nodes = X_current.size(0)

        rollout_preds = []
        ground_truth_list = []
        rmse_list = []

        inflow_seq = rollout_data["inflow"].to(device)
        precip_seq = rollout_data["precipitation"].to(device)
        wd_gt_seq = rollout_data["water_depth_gt"].to(device)

        X_iter = X_current.clone()

        for t in range(rollout_length):
            # columns: 12 static, then the depth window, then the volume window
            static_part = X_iter[
                :, :12
            ]
            water_depth_window = X_iter[
                :, 12 : 12 + n_time_steps
            ]
            volume_window = X_iter[
                :, 12 + n_time_steps : 12 + 2 * n_time_steps
            ]

            X_input = torch.cat(
                [static_part, water_depth_window, volume_window], dim=1
            )

            # the model predicts changes, so add them to the latest step
            pred = model(X_input, edge_features, g)
            new_wd = water_depth_window[:, -1:] + pred[:, 0:1]
            new_vol = volume_window[:, -1:] + pred[:, 1:2]

            # slide the window: drop the oldest step, append the prediction
            water_depth_updated = torch.cat([water_depth_window[:, 1:], new_wd], dim=1)
            volume_updated = torch.cat([volume_window[:, 1:], new_vol], dim=1)

            # columns 10-11 hold inflow and precipitation, the only static
            # inputs that change during the rollout
            new_flow = inflow_seq[t].unsqueeze(0).expand(num_nodes, 1)
            new_precip = precip_seq[t].unsqueeze(0).expand(num_nodes, 1)
            static_part_updated = static_part.clone()
            static_part_updated[:, 10:12] = torch.cat([new_flow, new_precip], dim=1)

            X_iter = torch.cat(
                [static_part_updated, water_depth_updated, volume_updated], dim=1
            )

            rollout_preds.append(new_wd.squeeze(1).detach().cpu())
            ground_truth_list.append(wd_gt_seq[t].detach().cpu())

            rmse = torch.sqrt(
                torch.mean((new_wd.squeeze(1) - wd_gt_seq[t]) ** 2)
            ).item()
            rmse_list.append(rmse)

        all_rmse_all.append(rmse_list)
        mean_rmse_sample = sum(rmse_list) / len(rmse_list)
        sample_id = idx
        print(f"Hydrograph {sample_id}: Mean RMSE = {mean_rmse_sample:.4f}")

        anim_filename = os.path.join(anim_output_dir, f"animation_{sample_id}.gif")
        create_animation(rollout_preds, ground_truth_list, g, rmse_list, anim_filename)

    all_rmse_tensor = torch.tensor(all_rmse_all)
    overall_mean_rmse = torch.mean(all_rmse_tensor, dim=0)
    overall_std_rmse = torch.std(all_rmse_tensor, dim=0)
    print("Overall Mean RMSE over rollout steps:", overall_mean_rmse)
    print("Overall Std RMSE over rollout steps:", overall_std_rmse)

    timesteps = [(i + 1) * (20 / 60) for i in range(rollout_length)]
    plt.figure(figsize=(10, 6))
    plt.plot(timesteps, overall_mean_rmse.numpy(), label="Mean RMSE", linewidth=3)
    plt.fill_between(
        timesteps,
        (overall_mean_rmse - overall_std_rmse).numpy(),
        (overall_mean_rmse + overall_std_rmse).numpy(),
        alpha=0.3,
        label="± Std",
    )
    plt.xlabel("Time (Hours)", fontsize=20)
    plt.ylabel("RMSE (Water Depth)", fontsize=20)
    plt.title("Overall RMSE Curve Over Rollout", fontsize=24)
    plt.legend(fontsize=16)
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    main()
