"""Spatial colour based directed hyperedge construction."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans


def coloured_hyperedges(positions: np.ndarray, free_cells: np.ndarray,
                        comm_radius: float = 7.0, colour_fraction: float = 0.1,
                        seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build singleton-head directed hyperedges using spatial colour groups.

    Each head receives one hyperedge for every colour represented by nearby
    agents. Members share the colour assigned to their occupied grid cell.
    Returns flat tail node indices, a tail-to-edge map, and edge head indices.
    """
    positions = np.asarray(positions, dtype=np.float64)
    free_cells = np.asarray(free_cells, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 2:
        raise ValueError("positions must have shape [agents, 2]")
    if free_cells.ndim != 2 or free_cells.shape[1] != 2 or len(free_cells) == 0:
        raise ValueError("free_cells must be a non-empty [cells, 2] array")
    k = max(1, min(len(free_cells), int(round(len(free_cells) * colour_fraction))))
    labels = KMeans(n_clusters=k, n_init=1, random_state=seed).fit_predict(free_cells)
    cell_colour = {tuple(cell): int(colour) for cell, colour in zip(free_cells, labels)}
    agent_colour = np.array([cell_colour[tuple(p)] for p in positions], dtype=np.int64)

    tails: list[int] = []
    tail_edges: list[int] = []
    heads: list[int] = []
    for head, pos in enumerate(positions):
        nearby = np.linalg.norm(positions - pos, axis=1) <= comm_radius
        for colour in np.unique(agent_colour[nearby]):
            members = np.flatnonzero(nearby & (agent_colour == colour))
            group = np.unique(np.append(members, head))
            edge_id = len(heads)
            heads.append(head)
            tails.extend(group.tolist())
            tail_edges.extend([edge_id] * len(group))
    return (np.asarray(tails, dtype=np.int64), np.asarray(tail_edges, dtype=np.int64),
            np.asarray(heads, dtype=np.int64))
