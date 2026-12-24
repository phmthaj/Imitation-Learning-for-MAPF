# HMAGAT

Implementation of HMAGAT based on [Pairwise is Not Enough: Hypergraph Neural Networks for Multi-Agent Pathfinding](https://arxiv.org/abs/2602.06733).

The policy uses a local observation encoder, directed hypergraph attention, and an action decoder. The observation encoder can be selected as CNN or ViT.

```sh
python -m hmagat.make_scene --output data/demo.pt
python -m hmagat.train --data data/demo.pt --encoder cnn --output runs/cnn.pt
python -m hmagat.train --data data/demo.pt --encoder vit --output runs/vit.pt
python -m hmagat.simulate --checkpoint runs/cnn.pt --scene data/demo.pt --output runs/rollout.svg
```
