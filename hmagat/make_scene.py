"""Create small reproducible coloured-hypergraph demonstrations for smoke runs."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import torch

from hmagat.hypergraph import coloured_hyperedges


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/demo.pt")
    parser.add_argument("--scenes", type=int, default=32)
    parser.add_argument("--agents", type=int, default=12)
    parser.add_argument("--radius", type=int, default=5)
    parser.add_argument("--seed", type=int, default=3)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    records = []
    side = args.radius * 2 + 1
    free_cells = np.array([(y, x) for y in range(side) for x in range(side)])
    for _ in range(args.scenes):
        chosen = rng.choice(len(free_cells), args.agents, replace=False)
        positions = free_cells[chosen]
        target = free_cells[rng.choice(len(free_cells), args.agents, replace=False)]
        obs = np.zeros((args.agents, 4, side, side), dtype=np.float32)
        offsets = np.array([(y, x) for y in range(-args.radius, args.radius + 1)
                            for x in range(-args.radius, args.radius + 1)])
        for i, pos in enumerate(positions):
            for j, other in enumerate(positions):
                if i != j:
                    rel = other - pos + args.radius
                    if np.all((rel >= 0) & (rel < side)):
                        obs[i, 1, rel[0], rel[1]] = 1.0
            direction = target[i] - pos
            norm = np.abs(direction).sum()
            if norm:
                obs[i, 2] = (offsets @ direction / norm).reshape(side, side) / max(args.radius, 1)
            cost = np.abs(offsets + pos - target[i]).sum(axis=1)
            origin_cost = np.abs(pos - target[i]).sum()
            obs[i, 3] = ((cost - origin_cost) / max(2 * args.radius, 1)).reshape(side, side)
        # Five action classes: wait, north, east, south, west.
        delta = target - positions
        actions = np.zeros(args.agents, dtype=np.int64)
        for i, (dy, dx) in enumerate(delta):
            if abs(dy) >= abs(dx) and dy:
                actions[i] = 3 if dy > 0 else 1
            elif dx:
                actions[i] = 2 if dx > 0 else 4
        tail, membership, head = coloured_hyperedges(positions, free_cells,
                                                     comm_radius=3.0, seed=args.seed)
        records.append({
            "observations": torch.from_numpy(obs), "actions": torch.from_numpy(actions),
            "tail_index": torch.from_numpy(tail), "tail_to_edge": torch.from_numpy(membership),
            "head_index": torch.from_numpy(head),
            "positions": torch.from_numpy(positions.astype(np.float32)),
            "goals": torch.from_numpy(target.astype(np.float32)),
        })
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(records, path)
    print(f"wrote {len(records)} scenes to {path}")


if __name__ == "__main__":
    main()
