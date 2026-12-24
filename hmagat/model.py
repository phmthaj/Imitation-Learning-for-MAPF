"""HMAGAT policy primitives implemented directly from the paper equations."""

from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


class LocalObservationEncoder(nn.Module):
    """Encode one CxHxW local grid using a CNN or a small ViT."""

    def __init__(self, channels: int = 4, width: int = 128, mode: str = "cnn",
                 image_size: int = 11, patch_size: int = 1, depth: int = 2,
                 heads: int = 4):
        super().__init__()
        self.mode = mode.lower()
        self.width = width
        if self.mode == "cnn":
            self.encoder = nn.Sequential(
                nn.Conv2d(channels, 32, 3, padding=1), nn.GELU(),
                nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GELU(),
                nn.Conv2d(64, width, 3, stride=2, padding=1), nn.GELU(),
                nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            )
        elif self.mode == "vit":
            if width % heads:
                raise ValueError("width must be divisible by heads")
            self.patch = nn.Conv2d(channels, width, patch_size, stride=patch_size)
            grid = math.ceil(image_size / patch_size)
            self.position = nn.Parameter(torch.zeros(1, grid * grid + 1, width))
            self.class_token = nn.Parameter(torch.zeros(1, 1, width))
            block = nn.TransformerEncoderLayer(
                width, heads, 4 * width, batch_first=True, norm_first=True,
                activation="gelu",
            )
            self.transformer = nn.TransformerEncoder(block, depth)
            self.norm = nn.LayerNorm(width)
            nn.init.trunc_normal_(self.position, std=0.02)
            nn.init.trunc_normal_(self.class_token, std=0.02)
        else:
            raise ValueError("mode must be 'cnn' or 'vit'")

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        if self.mode == "cnn":
            return self.encoder(observations)
        tokens = self.patch(observations).flatten(2).transpose(1, 2)
        cls = self.class_token.expand(tokens.shape[0], -1, -1)
        tokens = torch.cat((cls, tokens), dim=1)
        if tokens.shape[1] != self.position.shape[1]:
            raise ValueError("observation size differs from configured ViT image_size")
        return self.norm(self.transformer(tokens + self.position)[:, 0])


def _segment_softmax(scores: torch.Tensor, segment: torch.Tensor, count: int) -> torch.Tensor:
    """Stable softmax over entries that share a segment id."""
    if scores.numel() == 0:
        return scores
    maxima = scores.new_full((count,), -torch.inf)
    maxima.scatter_reduce_(0, segment, scores, reduce="amax", include_self=True)
    exp = (scores - maxima[segment]).exp()
    denom = scores.new_zeros(count).index_add_(0, segment, exp)
    return exp / denom[segment].clamp_min(torch.finfo(scores.dtype).tiny)


class DirectedHypergraphAttention(nn.Module):
    """Two-stage tail-to-hyperedge-to-head attention for one scene."""

    def __init__(self, width: int, edge_features: int = 3):
        super().__init__()
        self.width = width
        self.node_key = nn.Linear(width, width, bias=False)
        self.node_value = nn.Linear(width, width, bias=False)
        self.edge_key = nn.Linear(edge_features, width, bias=False)
        self.edge_value = nn.Linear(edge_features, width, bias=False)
        self.tail_query = nn.Linear(width, width, bias=False)
        self.head_query = nn.Linear(width, width, bias=False)
        self.edge_query = nn.Linear(width, width, bias=False)
        self.edge_to_head = nn.Linear(width, width, bias=False)
        self.self_map = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)

    def forward(self, nodes: torch.Tensor, tail_index: torch.Tensor,
                tail_to_edge: torch.Tensor, head_index: torch.Tensor,
                edge_features: torch.Tensor | None = None) -> torch.Tensor:
        n, edges = nodes.shape[0], head_index.numel()
        if tail_index.numel() == 0 or edges == 0:
            return self.norm(F.gelu(self.self_map(nodes)))
        device = nodes.device
        tail_index = tail_index.to(device=device, dtype=torch.long)
        tail_to_edge = tail_to_edge.to(device=device, dtype=torch.long)
        head_index = head_index.to(device=device, dtype=torch.long)
        if edge_features is None:
            edge_features = nodes.new_zeros((tail_index.numel(), self.edge_key.in_features))
        else:
            edge_features = edge_features.to(device=device, dtype=nodes.dtype)

        # Within each hyperedge, attend from its head agent to all tail agents.
        q_tail = self.tail_query(nodes[head_index[tail_to_edge]])
        k_tail = self.node_key(nodes[tail_index]) + self.edge_key(edge_features)
        score_tail = F.leaky_relu((q_tail * k_tail).sum(-1) / math.sqrt(self.width), 0.2)
        alpha_tail = _segment_softmax(score_tail, tail_to_edge, edges)
        values = self.node_value(nodes[tail_index]) + self.edge_value(edge_features)
        hyperedges = nodes.new_zeros((edges, self.width))
        hyperedges.index_add_(0, tail_to_edge, alpha_tail[:, None] * values)

        # For each head node, attend over its incoming hyperedges.
        edge_ids = torch.arange(edges, device=device)
        q_head = self.head_query(nodes[head_index])
        k_edge = self.edge_query(hyperedges)
        score_head = F.leaky_relu((q_head * k_edge).sum(-1) / math.sqrt(self.width), 0.2)
        alpha_head = _segment_softmax(score_head, head_index, n)
        messages = nodes.new_zeros((n, self.width))
        messages.index_add_(0, head_index, alpha_head[:, None] * self.edge_to_head(hyperedges))
        return self.norm(F.gelu(self.self_map(nodes) + messages))


class HMAGAT(nn.Module):
    """Per-agent policy with stacked directed hypergraph attention layers."""

    def __init__(self, observation_channels: int = 4, observation_size: int = 11,
                 width: int = 128, layers: int = 3, encoder: str = "cnn",
                 patch_size: int = 1, actions: int = 5, edge_features: int = 3):
        super().__init__()
        self.encoder = LocalObservationEncoder(
            observation_channels, width, encoder, observation_size, patch_size
        )
        self.interaction = nn.ModuleList(
            DirectedHypergraphAttention(width, edge_features) for _ in range(layers)
        )
        self.policy = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, actions))

    def forward(self, observations: torch.Tensor, tail_index: torch.Tensor,
                tail_to_edge: torch.Tensor, head_index: torch.Tensor,
                edge_features: torch.Tensor | None = None) -> torch.Tensor:
        nodes = self.encoder(observations)
        for layer in self.interaction:
            nodes = layer(nodes, tail_index, tail_to_edge, head_index, edge_features)
        return self.policy(nodes)
