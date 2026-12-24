# HMAGAT: paper-based implementation

This repository contains a fresh implementation of the HMAGAT policy components from [Pairwise is Not Enough](https://arxiv.org/abs/2602.06733). The code under `hmagat/` is written for this repository and does not import the paper authors' HMAGAT package. It includes a CNN or ViT local observation encoder, directed tail-to-hyperedge-to-head attention, spatial colour hyperedge construction, imitation training, and a small SVG rollout simulator.

## Model

An observation for each agent has shape `[4, H, W]`: obstacle, nearby-agent, goal-direction, and normalized cost-to-go channels. `HMAGAT` encodes each observation, applies three directed hypergraph attention layers by default, and predicts five actions (wait, north, east, south, west).

Choose an encoder with `--encoder cnn` or `--encoder vit`. The ViT uses learned position embeddings and a class token. Hyperedge memberships are supplied as a flattened `tail_index`, `tail_to_edge` mapping, and one `head_index` per directed hyperedge. Attention is normalized once over the members of each tail and again over incoming hyperedges for each head agent.

## Quick run

The included sample generator creates a small synthetic dataset for exercising the training and simulation code. It is a smoke/demo dataset, not expert demonstrations or a benchmark result.

```sh
python -m hmagat.make_scene --output data/demo.pt
python -m hmagat.train --data data/demo.pt --encoder cnn --output runs/cnn.pt
python -m hmagat.train --data data/demo.pt --encoder vit --output runs/vit.pt
python -m hmagat.simulate --checkpoint runs/cnn.pt --scene data/demo.pt --output runs/rollout.svg
```

For real imitation learning, pass `hmagat.train` a Torch file containing a list of scene dictionaries with `observations`, `actions`, `tail_index`, `tail_to_edge`, and `head_index`. Each observation tensor is `[agents, 4, H, W]`. `edge_features` is optional and has one three-value vector for each tail membership.

## Animation

`hmagat.simulate` writes a standalone animated SVG. Open it in a browser to view the rollout. This simulator is intentionally a small grid demo; it does not claim to reproduce POGEMA's full MAPF benchmark or collision-shielding behavior.

## Third-party materials

The `checkpoints/`, `dcc/`, `gpt/`, `lacam/`, `pibt/`, `scrimp/`, and `ssil/` directories are retained benchmark or reference materials from their respective upstream projects. They are separate from the new `hmagat/` implementation and remain subject to each project's licenses. The root `LICENSE` file is not included. The pretrained checkpoints are upstream weights, not models trained by this repository.

## Scope

The paper's architecture and core message-passing equations are implemented here. This compact implementation is not a reproduction of the paper's full data-generation, post-training, temperature-sampling, or reported benchmark pipeline. Results from the synthetic demo must not be presented as paper reproduction results.
