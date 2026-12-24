"""Run a learned policy on a tiny grid scene and write a self-contained SVG animation."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import torch

from hmagat.model import HMAGAT
from hmagat.hypergraph import coloured_hyperedges

MOVES = np.asarray(((0, 0), (-1, 0), (0, 1), (1, 0), (0, -1)))


def make_observations(positions: np.ndarray, goals: np.ndarray, side: int) -> torch.Tensor:
    radius = side // 2
    offsets = np.asarray([(y, x) for y in range(-radius, radius + 1)
                          for x in range(-radius, radius + 1)])
    result = np.zeros((len(positions), 4, side, side), dtype=np.float32)
    for i, pos in enumerate(positions):
        for j, other in enumerate(positions):
            if i != j:
                rel = other - pos + radius
                if np.all((rel >= 0) & (rel < side)):
                    result[i, 1, rel[0], rel[1]] = 1.0
        direction = goals[i] - pos
        norm = np.abs(direction).sum()
        if norm:
            result[i, 2] = (offsets @ direction / norm).reshape(side, side) / max(radius, 1)
        costs = np.abs(offsets + pos - goals[i]).sum(axis=1)
        origin = np.abs(pos - goals[i]).sum()
        result[i, 3] = ((costs - origin) / max(2 * radius, 1)).reshape(side, side)
    return torch.from_numpy(result)


def write_animation(path: Path, frames: list[np.ndarray], goals: np.ndarray, side: int) -> None:
    scale, pad = 34, 24
    width = height = side * scale + 2 * pad
    duration = max(1, len(frames) - 1)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="#f8fafc"/>']
    for y in range(side):
        for x in range(side):
            parts.append(f'<rect x="{pad+x*scale}" y="{pad+y*scale}" width="{scale}" height="{scale}" fill="none" stroke="#d5dce5"/>')
    for i, goal in enumerate(goals):
        x, y = pad + goal[1] * scale + scale / 2, pad + goal[0] * scale + scale / 2
        parts.append(f'<circle cx="{x}" cy="{y}" r="10" fill="none" stroke="#64748b" stroke-dasharray="3 2"/><text x="{x}" y="{y+4}" text-anchor="middle" font-size="11">{i}</text>')
    for agent in range(len(goals)):
        xs = ";".join(str(pad + frame[agent, 1] * scale + scale / 2) for frame in frames)
        ys = ";".join(str(pad + frame[agent, 0] * scale + scale / 2) for frame in frames)
        parts.append(f'<circle r="11" fill="#2563eb"><animate attributeName="cx" values="{xs}" dur="{duration}s" repeatCount="indefinite"/><animate attributeName="cy" values="{ys}" dur="{duration}s" repeatCount="indefinite"/></circle>')
    parts.append('</svg>')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--scene", default="data/demo.pt")
    parser.add_argument("--output", default="runs/rollout.svg")
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = saved["config"]
    model = HMAGAT(observation_size=config["observation_size"], width=config["width"],
                   layers=config["layers"], encoder=config["encoder"]).to(args.device)
    model.load_state_dict(saved["state_dict"])
    model.eval()
    scene = torch.load(args.scene, map_location="cpu", weights_only=False)[0]
    side = scene["observations"].shape[-1]
    positions = scene["positions"].numpy().astype(np.int64)
    goals = scene["goals"].numpy().astype(np.int64)
    free = np.asarray([(y, x) for y in range(side) for x in range(side)])
    frames = [positions.copy()]
    device = torch.device(args.device)
    with torch.no_grad():
        for _ in range(args.steps):
            tails, member_edge, heads = coloured_hyperedges(positions, free, comm_radius=3.0)
            obs = make_observations(positions, goals, side).to(device)
            logits = model(obs, torch.from_numpy(tails), torch.from_numpy(member_edge), torch.from_numpy(heads))
            actions = logits.argmax(-1).cpu().numpy()
            proposed = positions + MOVES[actions]
            # Deterministic local collision filter: reject duplicate targets and swaps.
            accepted = positions.copy()
            claimed: set[tuple[int, int]] = set()
            for i, candidate in enumerate(proposed):
                key = tuple(candidate.tolist())
                swap = any(np.array_equal(candidate, positions[j]) and np.array_equal(proposed[j], positions[i])
                           for j in range(len(positions)) if j != i)
                if 0 <= candidate[0] < side and 0 <= candidate[1] < side and key not in claimed and not swap:
                    accepted[i] = candidate
                    claimed.add(key)
                else:
                    claimed.add(tuple(positions[i].tolist()))
            positions = accepted
            frames.append(positions.copy())
            if np.array_equal(positions, goals):
                break
    write_animation(Path(args.output), frames, goals, side)
    print(f"wrote {len(frames)-1} simulated steps to {args.output}")


if __name__ == "__main__":
    main()
