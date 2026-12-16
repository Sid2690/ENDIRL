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

"""MeshGraphKAN (the HydroGraphNet model), standalone.

Condensed from NVIDIA PhysicsNeMo so the example runs without the library:
  physicsnemo/models/meshgraphnet/meshgraphnet.py   MeshGraphNet, processor
  physicsnemo/models/meshgraphnet/meshgraphkan.py   MeshGraphKAN
  physicsnemo/nn/module/kan_layers.py               KolmogorovArnoldNetwork
  physicsnemo/nn/module/gnn_layers/*.py             MLP, edge and node blocks

Only the PyG homogeneous-graph path is kept. Dropped: Transformer Engine
LayerNorm (plain nn.LayerNorm is used), the nvFuser SiLU recompute path, and
the physicsnemo Module/metadata wrapper. Submodule names match upstream, so a
state_dict saved from the upstream model loads here. Edge aggregation uses
native torch scatter instead of torch_scatter.
"""

import io
import json
import zipfile
from contextlib import nullcontext
from itertools import chain
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.checkpoint import checkpoint


def get_activation(name: str) -> nn.Module:
    """Build an activation module by name, from the subset MeshGraphNet uses.

    Args:
        name: one of relu, silu, gelu, elu, leaky_relu, tanh or identity.

    Returns:
        A new activation module.

    Raises:
        KeyError: if the name is not supported.
    """
    acts = {"relu": nn.ReLU, "silu": nn.SiLU, "gelu": nn.GELU, "elu": nn.ELU,
            "leaky_relu": nn.LeakyReLU, "tanh": nn.Tanh, "identity": nn.Identity}
    if name not in acts:
        raise KeyError(f"Activation function {name} not found")
    return acts[name]()


def _checkpoint_identity(layer, *args, **kwargs):
    """Call a layer directly, standing in for torch's checkpoint when it is off.

    Args:
        layer: callable to run.
        *args: forwarded to the layer.
        **kwargs: checkpoint options, ignored.

    Returns:
        Whatever the layer returns.
    """
    return layer(*args)


# -- graph ops (connectivity comes from graph.edge_index) -------------------

def concat_efeat(efeat: Tensor, nfeat: Tensor, graph) -> Tensor:
    """Concatenate edge features with source and destination node features.

    Args:
        efeat: edge features (N_edges, D_edge).
        nfeat: node features (N_nodes, D_node).
        graph: PyG graph supplying edge_index.

    Returns:
        Tensor of shape (N_edges, D_edge + 2 * D_node).
    """
    src_idx, dst_idx = graph.edge_index.long()
    return torch.cat((efeat, nfeat[src_idx], nfeat[dst_idx]), dim=1)


def sum_efeat(efeat: Tensor, nfeat: tuple[Tensor, Tensor], graph) -> Tensor:
    """Sum edge features with source and destination node features.

    Args:
        efeat: edge features (N_edges, D).
        nfeat: tuple of source and destination features, each (N_nodes, D).
        graph: PyG graph supplying edge_index.

    Returns:
        Tensor of shape (N_edges, D).
    """
    src_feat, dst_feat = nfeat
    src, dst = graph.edge_index.long()
    return efeat + src_feat[src] + dst_feat[dst]


def aggregate_and_concat(efeat: Tensor, nfeat: Tensor, graph,
                         aggregation: str) -> Tensor:
    """Aggregate edge features onto destination nodes, then concat node features.

    Args:
        efeat: edge features (N_edges, D_edge).
        nfeat: node features (N_nodes, D_node).
        graph: PyG graph supplying edge_index.
        aggregation: "sum" or "mean"; a node with no incoming edges gets zeros.

    Returns:
        Tensor of shape (N_nodes, D_edge + D_node).

    Raises:
        RuntimeError: if aggregation is neither "sum" nor "mean".
    """
    _, dst = graph.edge_index.long()
    h_dest = torch.zeros(nfeat.shape[0], efeat.shape[1],
                         dtype=efeat.dtype, device=efeat.device)
    h_dest = h_dest.index_add(0, dst, efeat)
    if aggregation == "mean":
        count = torch.zeros(nfeat.shape[0], dtype=efeat.dtype, device=efeat.device)
        count = count.index_add(0, dst, torch.ones_like(dst, dtype=efeat.dtype))
        h_dest = h_dest / count.clamp(min=1).unsqueeze(-1)
    elif aggregation != "sum":
        raise RuntimeError("Aggregation should be either 'sum' or 'mean'")
    return torch.cat((h_dest, nfeat), -1)


# -- layers --------------------------------------------------------------------

class KolmogorovArnoldNetwork(nn.Module):
    """KAN layer using Fourier-based function approximation."""

    def __init__(self, input_dim, output_dim, num_harmonics=5, add_bias=True):
        """Create the Fourier coefficients.

        Args:
            input_dim: number of input features.
            output_dim: number of output features.
            num_harmonics: cosine and sine pairs per input-output connection.
            add_bias: add a learned offset to each output.
        """
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_harmonics = num_harmonics
        self.add_bias = add_bias

        # shape: [2, output_dim, input_dim, num_harmonics] (cosine, sine)
        self.fourier_coeffs = nn.Parameter(
            torch.randn(2, output_dim, input_dim, num_harmonics)
            / (np.sqrt(input_dim) * np.sqrt(num_harmonics))
        )
        if self.add_bias:
            self.bias = nn.Parameter(torch.zeros(1, output_dim))

    def forward(self, x: Tensor) -> Tensor:
        """Evaluate the Fourier series of every input and sum over inputs.

        Args:
            x: inputs (batch, input_dim).

        Returns:
            Tensor of shape (batch, output_dim).
        """
        batch_size = x.size(0)
        x = x.view(batch_size, self.input_dim, 1)
        k = torch.arange(1, self.num_harmonics + 1, device=x.device).view(
            1, 1, self.num_harmonics
        )
        cos_terms = torch.cos(k * x)
        sin_terms = torch.sin(k * x)
        y_cos = torch.einsum("bij,oij->bo", cos_terms, self.fourier_coeffs[0])
        y_sin = torch.einsum("bij,oij->bo", sin_terms, self.fourier_coeffs[1])
        y = y_cos + y_sin
        if self.add_bias:
            y = y + self.bias
        return y


class MeshGraphMLP(nn.Module):
    """Linear layers with activations, plus a LayerNorm after the last one."""

    def __init__(self, input_dim: int, output_dim: int = 512, hidden_dim: int = 512,
                 hidden_layers: int | None = 1, activation_fn: nn.Module = nn.SiLU(),
                 norm_type: str | None = "LayerNorm"):
        """Build the layer stack.

        Args:
            input_dim: number of input features.
            output_dim: number of output features.
            hidden_dim: width of the hidden layers.
            hidden_layers: number of hidden layers; None makes the block an
                identity.
            activation_fn: activation module, shared by every hidden layer.
            norm_type: any value but None adds a LayerNorm after the last layer.
        """
        super().__init__()
        if hidden_layers is not None:
            layers = [nn.Linear(input_dim, hidden_dim), activation_fn]
            self.hidden_layers = hidden_layers
            for _ in range(hidden_layers - 1):
                layers += [nn.Linear(hidden_dim, hidden_dim), activation_fn]
            layers.append(nn.Linear(hidden_dim, output_dim))
            self.norm_type = norm_type
            if norm_type is not None:
                layers.append(nn.LayerNorm(output_dim))
            self.model = nn.Sequential(*layers)
        else:
            self.model = nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        """Apply the layers.

        Args:
            x: inputs (N, input_dim).

        Returns:
            Tensor of shape (N, output_dim), or x unchanged for an identity block.
        """
        return self.model(x)


class MeshGraphEdgeMLPConcat(MeshGraphMLP):
    """Edge MLP over concat(edge, src node, dst node) features."""

    def __init__(self, efeat_dim=512, src_dim=512, dst_dim=512, output_dim=512,
                 hidden_dim=512, hidden_layers=2, activation_fn=nn.SiLU(),
                 norm_type="LayerNorm"):
        """Size the MLP for the concatenated input.

        Args:
            efeat_dim: number of edge features.
            src_dim: number of source node features.
            dst_dim: number of destination node features.
            output_dim: number of output features per edge.
            hidden_dim: width of the hidden layers.
            hidden_layers: number of hidden layers.
            activation_fn: activation module, shared by every hidden layer.
            norm_type: any value but None adds a LayerNorm after the last layer.
        """
        super().__init__(efeat_dim + src_dim + dst_dim, output_dim, hidden_dim,
                         hidden_layers, activation_fn, norm_type)

    def forward(self, efeat: Tensor, nfeat: Tensor, graph) -> Tensor:
        """Transform each edge together with its two end nodes.

        Args:
            efeat: edge features (N_edges, efeat_dim).
            nfeat: node features (N_nodes, D_node).
            graph: PyG graph supplying edge_index.

        Returns:
            Tensor of shape (N_edges, output_dim).
        """
        return self.model(concat_efeat(efeat, nfeat, graph))


class MeshGraphEdgeMLPSum(nn.Module):
    """Concat trick: transform edge, src and dst features separately, then sum.

    Mathematically the same as MeshGraphEdgeMLPConcat but avoids materialising
    the concatenated edge tensor.
    """

    def __init__(self, efeat_dim, src_dim, dst_dim, output_dim=512, hidden_dim=512,
                 hidden_layers=1, activation_fn=nn.SiLU(), norm_type="LayerNorm",
                 bias=True):
        """Create the split first layer and the MLP that follows it.

        Args:
            efeat_dim: number of edge features.
            src_dim: number of source node features.
            dst_dim: number of destination node features.
            output_dim: number of output features per edge.
            hidden_dim: width of the hidden layers.
            hidden_layers: number of hidden layers.
            activation_fn: activation module, shared by every hidden layer.
            norm_type: any value but None adds a LayerNorm after the last layer.
            bias: add a bias to the split first layer.
        """
        super().__init__()
        self.efeat_dim = efeat_dim
        self.src_dim = src_dim
        self.dst_dim = dst_dim

        # same init sequence as the concat MLP's first linear layer
        tmp_lin = nn.Linear(efeat_dim + src_dim + dst_dim, hidden_dim, bias=bias)
        w_efeat, w_src, w_dst = torch.split(
            tmp_lin.weight, [efeat_dim, src_dim, dst_dim], dim=1
        )
        self.lin_efeat = nn.Parameter(w_efeat)
        self.lin_src = nn.Parameter(w_src)
        self.lin_dst = nn.Parameter(w_dst)
        self.bias = tmp_lin.bias if bias else None

        layers = [activation_fn]
        self.hidden_layers = hidden_layers
        for _ in range(hidden_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), activation_fn]
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.norm_type = norm_type
        if norm_type is not None:
            layers.append(nn.LayerNorm(output_dim))
        self.model = nn.Sequential(*layers)

    def forward(self, efeat: Tensor, nfeat: Tensor, graph) -> Tensor:
        """Transform edge and node features separately, sum per edge, then apply the MLP.

        Args:
            efeat: edge features (N_edges, efeat_dim).
            nfeat: node features (N_nodes, D_node).
            graph: PyG graph supplying edge_index.

        Returns:
            Tensor of shape (N_edges, output_dim).
        """
        mlp_efeat = nn.functional.linear(efeat, self.lin_efeat, None)
        mlp_src = nn.functional.linear(nfeat, self.lin_src, None)
        mlp_dst = nn.functional.linear(nfeat, self.lin_dst, self.bias)
        return self.model(sum_efeat(mlp_efeat, (mlp_src, mlp_dst), graph))


class MeshEdgeBlock(nn.Module):
    """Edge update with residual connection."""

    def __init__(self, input_dim_nodes=512, input_dim_edges=512, output_dim=512,
                 hidden_dim=512, hidden_layers=1, activation_fn=nn.SiLU(),
                 norm_type="LayerNorm", do_concat_trick=False):
        """Build the edge MLP.

        Args:
            input_dim_nodes: number of node features.
            input_dim_edges: number of edge features.
            output_dim: number of output features per edge; must equal
                input_dim_edges for the residual connection.
            hidden_dim: width of the hidden layers.
            hidden_layers: number of hidden layers.
            activation_fn: activation module, shared by every hidden layer.
            norm_type: any value but None adds a LayerNorm after the last layer.
            do_concat_trick: use the split edge MLP, which saves memory and gives
                the same result.
        """
        super().__init__()
        MLP = MeshGraphEdgeMLPSum if do_concat_trick else MeshGraphEdgeMLPConcat
        self.edge_mlp = MLP(
            efeat_dim=input_dim_edges,
            src_dim=input_dim_nodes,
            dst_dim=input_dim_nodes,
            output_dim=output_dim,
            hidden_dim=hidden_dim,
            hidden_layers=hidden_layers,
            activation_fn=activation_fn,
            norm_type=norm_type,
        )

    def forward(self, efeat: Tensor, nfeat: Tensor, graph) -> tuple[Tensor, Tensor]:
        """Update the edge features.

        Args:
            efeat: edge features (N_edges, D_edge).
            nfeat: node features (N_nodes, D_node).
            graph: PyG graph supplying edge_index.

        Returns:
            Tuple of the updated edge features and the unchanged node features.
        """
        efeat_new = self.edge_mlp(efeat, nfeat, graph) + efeat
        return efeat_new, nfeat


class MeshNodeBlock(nn.Module):
    """Node update from aggregated incoming edges, with residual connection."""

    def __init__(self, aggregation="sum", input_dim_nodes=512, input_dim_edges=512,
                 output_dim=512, hidden_dim=512, hidden_layers=1,
                 activation_fn=nn.SiLU(), norm_type="LayerNorm"):
        """Build the node MLP.

        Args:
            aggregation: "sum" or "mean" over incoming edges.
            input_dim_nodes: number of node features.
            input_dim_edges: number of edge features.
            output_dim: number of output features per node; must equal
                input_dim_nodes for the residual connection.
            hidden_dim: width of the hidden layers.
            hidden_layers: number of hidden layers.
            activation_fn: activation module, shared by every hidden layer.
            norm_type: any value but None adds a LayerNorm after the last layer.
        """
        super().__init__()
        self.aggregation = aggregation
        self.node_mlp = MeshGraphMLP(
            input_dim=input_dim_nodes + input_dim_edges,
            output_dim=output_dim,
            hidden_dim=hidden_dim,
            hidden_layers=hidden_layers,
            activation_fn=activation_fn,
            norm_type=norm_type,
        )

    def forward(self, efeat: Tensor, nfeat: Tensor, graph) -> tuple[Tensor, Tensor]:
        """Update the node features.

        Args:
            efeat: edge features (N_edges, D_edge).
            nfeat: node features (N_nodes, D_node).
            graph: PyG graph supplying edge_index.

        Returns:
            Tuple of the unchanged edge features and the updated node features.
        """
        cat_feat = aggregate_and_concat(efeat, nfeat, graph, self.aggregation)
        nfeat_new = self.node_mlp(cat_feat) + nfeat
        return efeat, nfeat_new


# -- model ---------------------------------------------------------------------

class MeshGraphNetProcessor(nn.Module):
    """Stack of alternating edge and node update blocks."""

    def __init__(self, processor_size=15, input_dim_node=128, input_dim_edge=128,
                 num_layers_node=2, num_layers_edge=2,
                 aggregation: Literal["sum", "mean"] = "sum",
                 norm_type="LayerNorm", activation_fn=nn.ReLU(),
                 do_concat_trick=False, num_processor_checkpoint_segments=0,
                 checkpoint_offloading=False):
        """Build the blocks and set up gradient checkpointing.

        Args:
            processor_size: number of edge and node block pairs.
            input_dim_node: node feature width, kept through every block.
            input_dim_edge: edge feature width; must equal input_dim_node, since the
                node blocks output this width.
            num_layers_node: hidden layers in each node MLP.
            num_layers_edge: hidden layers in each edge MLP.
            aggregation: "sum" or "mean" over incoming edges.
            norm_type: any value but None adds a LayerNorm after the last layer of each MLP.
            activation_fn: activation module, shared by every block.
            do_concat_trick: use the split edge MLP.
            num_processor_checkpoint_segments: segments to checkpoint, trading
                compute for memory; 0 turns checkpointing off.
            checkpoint_offloading: keep saved tensors on the CPU; only applies when
                checkpointing is on.

        Raises:
            ValueError: if the blocks do not divide evenly into the segments.
        """
        super().__init__()
        self.processor_size = processor_size
        self.input_dim_node = input_dim_node
        self.input_dim_edge = input_dim_edge

        edge_blocks = [
            MeshEdgeBlock(input_dim_node, input_dim_edge, input_dim_edge,
                          input_dim_edge, num_layers_edge, activation_fn,
                          norm_type, do_concat_trick)
            for _ in range(processor_size)
        ]
        node_blocks = [
            MeshNodeBlock(aggregation, input_dim_node, input_dim_edge,
                          input_dim_edge, input_dim_edge, num_layers_node,
                          activation_fn, norm_type)
            for _ in range(processor_size)
        ]
        self.processor_layers = nn.ModuleList(list(chain(*zip(edge_blocks, node_blocks))))
        self.num_processor_layers = len(self.processor_layers)

        # gradient checkpointing over segments of processor layers
        segments = num_processor_checkpoint_segments
        if segments > 0:
            if self.num_processor_layers % segments != 0:
                raise ValueError("Processor layers must be a multiple of checkpoint_segments")
            size = self.num_processor_layers // segments
            self.checkpoint_segments = [
                (i, i + size) for i in range(0, self.num_processor_layers, size)
            ]
            self.checkpoint_fn = checkpoint
        else:
            self.checkpoint_segments = [(0, self.num_processor_layers)]
            self.checkpoint_fn = _checkpoint_identity
        if checkpoint_offloading and segments > 0:
            self.checkpoint_offload_ctx = torch.autograd.graph.save_on_cpu(pin_memory=True)
        else:
            self.checkpoint_offload_ctx = nullcontext()

    def _run_function(self, segment_start: int, segment_end: int):
        """Wrap a range of blocks in one function that can be checkpointed.

        Args:
            segment_start: index of the first block.
            segment_end: index after the last block.

        Returns:
            Function taking (node_features, edge_features, graph).
        """
        segment = self.processor_layers[segment_start:segment_end]

        def custom_forward(node_features, edge_features, graph):
            """Run the segment's blocks in order.

            Args:
                node_features: node features (N_nodes, D).
                edge_features: edge features (N_edges, D).
                graph: PyG graph supplying edge_index.

            Returns:
                Tuple of the updated edge features and node features.
            """
            for module in segment:
                edge_features, node_features = module(edge_features, node_features, graph)
            return edge_features, node_features

        return custom_forward

    def forward(self, node_features: Tensor, edge_features: Tensor, graph) -> Tensor:
        """Run every block over the graph.

        Args:
            node_features: encoded node features (N_nodes, D).
            edge_features: encoded edge features (N_edges, D).
            graph: PyG graph supplying edge_index.

        Returns:
            Updated node features; the final edge features are dropped.
        """
        with self.checkpoint_offload_ctx:
            for segment_start, segment_end in self.checkpoint_segments:
                edge_features, node_features = self.checkpoint_fn(
                    self._run_function(segment_start, segment_end),
                    node_features,
                    edge_features,
                    graph,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
        return node_features


class MeshGraphNet(nn.Module):
    """Encoder-processor-decoder MeshGraphNet (Pfaff et al., 2021)."""

    def __init__(self, input_dim_nodes: int, input_dim_edges: int, output_dim: int,
                 processor_size: int = 15, mlp_activation_fn: str = "relu",
                 num_layers_node_processor: int = 2, num_layers_edge_processor: int = 2,
                 hidden_dim_processor: int = 128, hidden_dim_node_encoder: int = 128,
                 num_layers_node_encoder: int = 2, hidden_dim_edge_encoder: int = 128,
                 num_layers_edge_encoder: int = 2, hidden_dim_node_decoder: int = 128,
                 num_layers_node_decoder: int = 2,
                 aggregation: Literal["sum", "mean"] = "sum",
                 do_concat_trick: bool = False,
                 num_processor_checkpoint_segments: int = 0,
                 checkpoint_offloading: bool = False):
        """Build the encoders, processor and decoder.

        Args:
            input_dim_nodes: number of node features.
            input_dim_edges: number of edge features.
            output_dim: number of outputs per node.
            processor_size: number of message-passing steps.
            mlp_activation_fn: activation name accepted by get_activation.
            num_layers_node_processor: hidden layers in each processor node MLP.
            num_layers_edge_processor: hidden layers in each processor edge MLP.
            hidden_dim_processor: feature width inside the processor.
            hidden_dim_node_encoder: hidden width of the node encoder.
            num_layers_node_encoder: hidden layers in the node encoder.
            hidden_dim_edge_encoder: hidden width of the edge encoder.
            num_layers_edge_encoder: hidden layers in the edge encoder.
            hidden_dim_node_decoder: hidden width of the node decoder.
            num_layers_node_decoder: hidden layers in the node decoder.
            aggregation: "sum" or "mean" over incoming edges.
            do_concat_trick: use the split edge MLP.
            num_processor_checkpoint_segments: processor segments to checkpoint; 0
                turns checkpointing off.
            checkpoint_offloading: keep checkpointed tensors on the CPU.
        """
        super().__init__()
        self.input_dim_nodes = input_dim_nodes
        self.input_dim_edges = input_dim_edges
        self.output_dim = output_dim
        activation_fn = get_activation(mlp_activation_fn)

        self.edge_encoder = MeshGraphMLP(
            input_dim_edges,
            output_dim=hidden_dim_processor,
            hidden_dim=hidden_dim_edge_encoder,
            hidden_layers=num_layers_edge_encoder,
            activation_fn=activation_fn,
            norm_type="LayerNorm",
        )
        self.node_encoder = MeshGraphMLP(
            input_dim_nodes,
            output_dim=hidden_dim_processor,
            hidden_dim=hidden_dim_node_encoder,
            hidden_layers=num_layers_node_encoder,
            activation_fn=activation_fn,
            norm_type="LayerNorm",
        )
        self.node_decoder = MeshGraphMLP(
            hidden_dim_processor,
            output_dim=output_dim,
            hidden_dim=hidden_dim_node_decoder,
            hidden_layers=num_layers_node_decoder,
            activation_fn=activation_fn,
            norm_type=None,
        )
        self.processor = MeshGraphNetProcessor(
            processor_size=processor_size,
            input_dim_node=hidden_dim_processor,
            input_dim_edge=hidden_dim_processor,
            num_layers_node=num_layers_node_processor,
            num_layers_edge=num_layers_edge_processor,
            aggregation=aggregation,
            norm_type="LayerNorm",
            activation_fn=activation_fn,
            do_concat_trick=do_concat_trick,
            num_processor_checkpoint_segments=num_processor_checkpoint_segments,
            checkpoint_offloading=checkpoint_offloading,
        )

    def forward(self, node_features: Tensor, edge_features: Tensor, graph,
                **kwargs) -> Tensor:
        """Predict the outputs for every node.

        Args:
            node_features: node features (N_nodes, input_dim_nodes).
            edge_features: edge features (N_edges, input_dim_edges).
            graph: PyG graph supplying edge_index.
            **kwargs: ignored.

        Returns:
            Tensor of shape (N_nodes, output_dim).

        Raises:
            ValueError: if either feature tensor has the wrong shape.
        """
        if node_features.ndim != 2 or node_features.shape[1] != self.input_dim_nodes:
            raise ValueError(
                f"Expected tensor of shape (N_nodes, {self.input_dim_nodes}) "
                f"but got tensor of shape {tuple(node_features.shape)}"
            )
        if edge_features.ndim != 2 or edge_features.shape[1] != self.input_dim_edges:
            raise ValueError(
                f"Expected tensor of shape (N_edges, {self.input_dim_edges}) "
                f"but got tensor of shape {tuple(edge_features.shape)}"
            )
        edge_features = self.edge_encoder(edge_features)
        node_features = self.node_encoder(node_features)
        x = self.processor(node_features, edge_features, graph)
        return self.node_decoder(x)


class MeshGraphKAN(MeshGraphNet):
    """MeshGraphNet with a Kolmogorov-Arnold Network node encoder (HydroGraphNet)."""

    def __init__(self, input_dim_nodes: int, input_dim_edges: int, output_dim: int,
                 processor_size: int = 15, mlp_activation_fn: str = "relu",
                 num_layers_node_processor: int = 2, num_layers_edge_processor: int = 2,
                 hidden_dim_processor: int = 128, hidden_dim_node_encoder: int = 128,
                 num_layers_node_encoder: int | None = 2,  # ignored for KAN
                 hidden_dim_edge_encoder: int = 128,
                 num_layers_edge_encoder: int | None = 2,
                 hidden_dim_node_decoder: int = 128,
                 num_layers_node_decoder: int | None = 2,
                 aggregation: Literal["sum", "mean"] = "sum",
                 do_concat_trick: bool = False,
                 num_processor_checkpoint_segments: int = 0,
                 checkpoint_offloading: bool = False,
                 num_harmonics: int = 5):
        """Build a MeshGraphNet, then swap its node encoder for the KAN layer.

        Args:
            input_dim_nodes: number of node features.
            input_dim_edges: number of edge features.
            output_dim: number of outputs per node.
            processor_size: number of message-passing steps.
            mlp_activation_fn: activation name accepted by get_activation.
            num_layers_node_processor: hidden layers in each processor node MLP.
            num_layers_edge_processor: hidden layers in each processor edge MLP.
            hidden_dim_processor: feature width inside the processor.
            hidden_dim_node_encoder: hidden width of the node encoder; no effect, as
                the KAN layer replaces it.
            num_layers_node_encoder: hidden layers in the node encoder; no effect,
                as above.
            hidden_dim_edge_encoder: hidden width of the edge encoder.
            num_layers_edge_encoder: hidden layers in the edge encoder.
            hidden_dim_node_decoder: hidden width of the node decoder.
            num_layers_node_decoder: hidden layers in the node decoder.
            aggregation: "sum" or "mean" over incoming edges.
            do_concat_trick: use the split edge MLP.
            num_processor_checkpoint_segments: processor segments to checkpoint; 0
                turns checkpointing off.
            checkpoint_offloading: keep checkpointed tensors on the CPU.
            num_harmonics: Fourier harmonics in the KAN node encoder.
        """
        super().__init__(
            input_dim_nodes=input_dim_nodes,
            input_dim_edges=input_dim_edges,
            output_dim=output_dim,
            processor_size=processor_size,
            mlp_activation_fn=mlp_activation_fn,
            num_layers_node_processor=num_layers_node_processor,
            num_layers_edge_processor=num_layers_edge_processor,
            hidden_dim_processor=hidden_dim_processor,
            hidden_dim_node_encoder=hidden_dim_node_encoder,
            num_layers_node_encoder=num_layers_node_encoder,
            hidden_dim_edge_encoder=hidden_dim_edge_encoder,
            num_layers_edge_encoder=num_layers_edge_encoder,
            hidden_dim_node_decoder=hidden_dim_node_decoder,
            num_layers_node_decoder=num_layers_node_decoder,
            aggregation=aggregation,
            do_concat_trick=do_concat_trick,
            num_processor_checkpoint_segments=num_processor_checkpoint_segments,
            checkpoint_offloading=checkpoint_offloading,
        )
        # replace the MLP node encoder with the KAN layer
        self.node_encoder = KolmogorovArnoldNetwork(
            input_dim=input_dim_nodes,
            output_dim=hidden_dim_processor,
            num_harmonics=num_harmonics,
            add_bias=True,
        )


def to_concat_trick(state: dict, hidden_dim_edge: int) -> dict:
    """Rewrite concat edge-MLP weights into the equivalent split (sum) form.

    The first edge layer W [e, x_src, x_dst] equals W_e e + W_s x_src + W_d x_dst,
    so W_s and W_d can be applied per node instead of per edge. Same outputs,
    ~20% faster on a mesh with 4x more edges than nodes.

    Args:
        state: state dict of a model built with ``do_concat_trick=False``.
        hidden_dim_edge: processor hidden size (width of the edge features).

    Returns:
        State dict for the same model built with ``do_concat_trick=True``.
    """
    out = {}
    h = hidden_dim_edge
    for k, v in state.items():
        if ".edge_mlp.model." not in k:
            out[k] = v
            continue
        pre, rest = k.split(".edge_mlp.model.")
        idx, kind = rest.split(".")
        if int(idx) == 0:
            if kind == "weight":
                out[f"{pre}.edge_mlp.lin_efeat"] = v[:, :h]
                out[f"{pre}.edge_mlp.lin_src"] = v[:, h:2 * h]
                out[f"{pre}.edge_mlp.lin_dst"] = v[:, 2 * h:]
            else:
                out[f"{pre}.edge_mlp.bias"] = v
        else:  # the split MLP has no leading linear layer, so indices shift by one
            out[f"{pre}.edge_mlp.model.{int(idx) - 1}.{kind}"] = v
    return out


def load_mdlus(path, device="cpu", concat_trick: bool = False) -> MeshGraphKAN:
    """Build a MeshGraphKAN from a PhysicsNeMo ``.mdlus`` file, without PhysicsNeMo.

    A ``.mdlus`` is a zip of ``args.json`` (constructor arguments) and
    ``model.pt`` (state dict).

    Args:
        path: the ``.mdlus`` file.
        device: where to load the weights.
        concat_trick: rebuild with the equivalent, faster split edge MLP.

    Returns:
        The model in eval mode.
    """
    with zipfile.ZipFile(path) as z:
        args = json.loads(z.read("args.json"))["__args__"]
        state = torch.load(io.BytesIO(z.read("model.pt")), map_location=device)
    args.pop("recompute_activation", None)  # nvFuser path not supported here
    if concat_trick and not args.get("do_concat_trick", False):
        state = to_concat_trick(state, args.get("hidden_dim_processor", 128))
        args["do_concat_trick"] = True
    model = MeshGraphKAN(**args)
    model.load_state_dict(state)
    return model.to(device).eval()
