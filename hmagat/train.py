"""Train the independent HMAGAT policy from a serialized demonstration set.

The data file is a torch-serialized list of scenes. Each record contains
observations [N,C,H,W], actions [N], tail_index, tail_to_edge, head_index and
optionally edge_features [members,3].
"""

from __future__ import annotations

import argparse
from pathlib import Path
import torch
from torch.nn import functional as F

from hmagat.model import HMAGAT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="torch file containing scene records")
    parser.add_argument("--output", default="runs/hmagat.pt")
    parser.add_argument("--encoder", choices=("cnn", "vit"), default="cnn")
    parser.add_argument("--observation-size", type=int, default=11)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    data = torch.load(args.data, map_location="cpu", weights_only=False)
    if not isinstance(data, list) or not data:
        raise ValueError("dataset must be a non-empty list of scene dictionaries")
    model = HMAGAT(observation_size=args.observation_size, width=args.width,
                   layers=args.layers, encoder=args.encoder).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    for epoch in range(args.epochs):
        total_loss = 0.0
        correct = count = 0
        model.train()
        for scene in data:
            obs = scene["observations"].to(args.device, dtype=torch.float32)
            action = scene["actions"].to(args.device, dtype=torch.long)
            edge_features = scene.get("edge_features")
            if edge_features is not None:
                edge_features = edge_features.to(args.device, dtype=torch.float32)
            logits = model(obs, scene["tail_index"], scene["tail_to_edge"],
                           scene["head_index"], edge_features)
            loss = F.cross_entropy(logits, action)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total_loss += float(loss.detach())
            correct += int((logits.argmax(-1) == action).sum())
            count += action.numel()
        print(f"epoch={epoch + 1} loss={total_loss / len(data):.5f} accuracy={correct / max(count, 1):.4f}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": vars(args), "state_dict": model.cpu().state_dict()}, output)


if __name__ == "__main__":
    main()
