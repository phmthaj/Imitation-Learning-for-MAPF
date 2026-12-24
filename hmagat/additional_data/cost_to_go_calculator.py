"""Breadth-first shortest-path distance maps for grid MAPF scenes."""

from __future__ import annotations

from collections import deque
import numpy as np


class DistTable:
    def __init__(self, grid: np.ndarray, goal: tuple[int, int]):
        self.grid = np.asarray(grid, dtype=bool)
        self.goal = tuple(goal)
        self._distance = np.full(self.grid.shape, -1, dtype=np.int64)
        gy, gx = self.goal
        if 0 <= gy < self.grid.shape[0] and 0 <= gx < self.grid.shape[1] and self.grid[gy, gx]:
            self._distance[gy, gx] = 0
            queue = deque([self.goal])
            while queue:
                y, x = queue.popleft()
                for yy, xx in ((y-1, x), (y+1, x), (y, x-1), (y, x+1)):
                    if (0 <= yy < self.grid.shape[0] and 0 <= xx < self.grid.shape[1]
                            and self.grid[yy, xx] and self._distance[yy, xx] < 0):
                        self._distance[yy, xx] = self._distance[y, x] + 1
                        queue.append((yy, xx))

    def get(self, target: tuple[int, int], invalid_result_value=None) -> int:
        y, x = target
        if not (0 <= y < self.grid.shape[0] and 0 <= x < self.grid.shape[1]):
            return invalid_result_value
        distance = int(self._distance[y, x])
        if distance < 0:
            return invalid_result_value
        return distance
