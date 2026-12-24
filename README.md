# HMAGAT for Multi-Agent Pathfinding

This repository contains HMAGAT, a hypergraph attention policy for multi-agent pathfinding, with the original CNN observation encoder and an additional ViT encoder. The model maps each agent's local grid observation to an embedding, applies directed hypergraph message passing, and predicts one of five movement actions. The upstream benchmark solvers, checkpoints, and POGEMA animation evaluation are also available.

## Encoders

The encoder is selected with `--cnn_mode`:

- `basic-CNN` (default): the original convolutional encoder.
- `ViT`: a compact vision transformer with patch size 1, learned positional embeddings, and a class token.
- `ResNetLarge_withMLP` and `MLP`: additional encoders retained from the upstream model.

Example training option:

```sh
--imitation_learning_model DirectionalHMAGAT --cnn_mode ViT
```

The ViT emits `--embedding_size` features per agent, so it can be used with the same hypergraph layers and decoder as the CNN.

## Repository layout

```text
hmagat/
  modules/agents.py             # CNN/ViT encoders, policy and model factory
  modules/model/                # graph and hypergraph attention layers
  hypergraph_gen_strategies/    # directed hypergraph construction
  imitation_dataset_pyg.py      # PyTorch Geometric dataset
  train_imitation_learning_pyg.py
  generate_hypergraphs.py
  convert_to_imitation_dataset.py
  runtime_data_generation.py
  collision_shielding.py
checkpoints/                    # HMAGAT, MAGAT and temperature sampler weights
test_imitation_learning_pyg.py  # Evaluation and SVG animation export
test_expert.py                  # Benchmark expert evaluation
grid_config_generator.py        # POGEMA grid generation utilities
assets/                         # Architecture figure
```

The training and evaluation entry points follow the upstream HMAGAT interface and expect its Python dependencies. The repository includes expert collection, benchmark solvers, and pretrained checkpoints as in the upstream project.

## Training and evaluation

Run the existing training entry point with your dataset configuration and select either encoder:

```sh
python -m hmagat.train_imitation_learning_pyg \
  --dataset_dir /path/to/dataset \
  --imitation_learning_model DirectionalHMAGAT \
  --cnn_mode ViT
```

Use `--cnn_mode basic-CNN` for the CNN baseline. Evaluation uses `test_imitation_learning_pyg.py` and the same encoder/model arguments recorded with the checkpoint.

## POGEMA animation

The evaluation script can save POGEMA's SVG animation for each tested map. Set `--svg_save_dir` to an output folder; the script wraps the environment with `AnimationMonitor` and saves `anim_0.svg`, `anim_1.svg`, and so on, together with each episode's hypergraph edge index.

```sh
python test_imitation_learning_pyg.py \
  --checkpoints_dir checkpoints/hmagat \
  --run_name hmagat \
  --imitation_learning_model DirectionalHMAGAT \
  --cnn_mode basic-CNN \
  --svg_save_dir ./animations
```

Change `--cnn_mode basic-CNN` to `--cnn_mode ViT` when evaluating a ViT checkpoint. The checkpoint must match the selected encoder.

## Expert data and benchmark

The original expert collection and testing scripts are retained. For example, create LaCAM demonstrations with `hmagat.run_expert`, convert them with `hmagat.convert_to_imitation_dataset`, and use `test_expert.py` to compare benchmark solvers. The detailed upstream dataset and benchmark commands are in the repository history and the scripts' `--help` options.

## Citation

HMAGAT is described in [Pairwise is Not Enough: Hypergraph Neural Networks for Multi-Agent Pathfinding](https://arxiv.org/abs/2602.06733).
