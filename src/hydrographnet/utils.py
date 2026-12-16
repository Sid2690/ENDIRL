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

"""Losses for HydroGraphNet training.

compute_physics_loss penalises predictions that create more water than the inflow
and rain can supply. custom_loss is a plain MSE on depth and volume.
"""

import torch
import torch.nn.functional as F


def compute_physics_loss(pred, physics_data, graph, delta_t=1200.0):
    """Penalise predicted volumes that break the water balance.

    Volumes are denormalised and summed over each graph, then checked twice:

      term1: the predicted volume must not exceed the past volume plus the average
             inflow and rain over the step
      term2: the future volume must not exceed the predicted volume plus the next
             step's inflow and rain

    Only an excess is penalised, never a shortfall. Each excess is divided by the
    graph's area and squared.

    Args:
        pred: model output (N_nodes, 2); only column 1, the normalised volume
            change, is used.
        physics_data: dict of tensors with one value per graph: past_volume and
            future_volume (normalised), avg_inflow, avg_precipitation,
            next_inflow, next_precip, volume_mean, volume_std, num_nodes,
            area_sum and infiltration_area_sum.
        graph: batched PyG graph; its batch vector maps nodes to graphs.
        delta_t: step length in s.

    Returns:
        Scalar loss averaged over the graphs.
    """
    unique_ids = torch.unique(graph.batch)
    predicted_diff = pred[:, 1]  # normalised volume change
    physics_losses = []

    for uid in unique_ids:
        mask = graph.batch == uid
        pred_diff_sum = predicted_diff[mask].sum()

        idx = (unique_ids == uid).nonzero(as_tuple=False).item()
        past_volume_norm = physics_data["past_volume"][idx]
        future_volume_norm = physics_data["future_volume"][idx]
        denorm_avg_inflow = physics_data["avg_inflow"][idx]
        denorm_avg_precip = physics_data["avg_precipitation"][idx]
        denorm_next_inflow = physics_data["next_inflow"][idx]
        denorm_next_precip = physics_data["next_precip"][idx]

        volume_mean = physics_data["volume_mean"][idx]
        volume_std = physics_data["volume_std"][idx]
        num_nodes = physics_data["num_nodes"][idx]
        area_sum = physics_data["area_sum"][idx]
        infiltration_area_sum = physics_data["infiltration_area_sum"][idx]

        # these are sums over nodes, so the mean is added once per node
        past_volume_denorm = past_volume_norm * volume_std + num_nodes * volume_mean
        future_volume_denorm = future_volume_norm * volume_std + num_nodes * volume_mean

        pred_total_volume = past_volume_denorm + volume_std * pred_diff_sum

        new_precip_term = denorm_avg_precip * infiltration_area_sum
        new_next_precip_term = denorm_next_precip * infiltration_area_sum

        excess1 = pred_total_volume - (
            past_volume_denorm + delta_t * (denorm_avg_inflow + new_precip_term)
        )
        excess2 = (
            future_volume_denorm
            - pred_total_volume
            - delta_t * (denorm_next_inflow + new_next_precip_term)
        )

        # relu keeps only the excess; a shortfall is not penalised
        term1 = F.relu(excess1 / area_sum) ** 2
        term2 = F.relu(excess2 / area_sum) ** 2

        physics_losses.append(term1 + term2)

    if physics_losses:
        return torch.stack(physics_losses).mean()
    else:
        return torch.tensor(0.0, device=pred.device)


def custom_loss(pred, targets):
    """Sum the MSE losses on depth and volume.

    Args:
        pred: model output (N_nodes, 2), depth change then volume change.
        targets: true changes, the same shape as pred.

    Returns:
        Dict with total_loss, loss_depth and loss_volume.
    """
    pred_depth = pred[:, 0]
    pred_volume = pred[:, 1]
    target_depth = targets[:, 0]
    target_volume = targets[:, 1]
    loss_depth = F.mse_loss(pred_depth, target_depth, reduction="mean")
    loss_volume = F.mse_loss(pred_volume, target_volume, reduction="mean")
    total_loss = loss_depth + loss_volume
    return {
        "total_loss": total_loss,
        "loss_depth": loss_depth,
        "loss_volume": loss_volume,
    }
