"""Small grid helpers used by the separately maintained benchmark adapters."""

from __future__ import annotations


def get_neighbors(grid, coord, moves):
    """Return legal neighboring coordinates, move indices, and a move mask."""
    y, x = coord
    if y < 0 or y >= grid.shape[0] or x < 0 or x >= grid.shape[1] or not grid[y, x]:
        return [], [], [False] * len(moves)
    neighbors, indices, mask = [], [], []
    for index, (dy, dx) in enumerate(moves):
        yy, xx = y + int(dy), x + int(dx)
        legal = 0 <= yy < grid.shape[0] and 0 <= xx < grid.shape[1] and bool(grid[yy, xx])
        mask.append(legal)
        if legal:
            neighbors.append((yy, xx))
            indices.append(index)
    return neighbors, indices, mask
