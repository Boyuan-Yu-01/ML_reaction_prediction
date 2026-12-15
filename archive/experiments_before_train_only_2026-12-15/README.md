# Reaction ranking at 100 and 500 epochs

Both runs use the original Models I and II, seed 42, the same five stratified folds, Adam with learning rate 0.001 and weight decay 0.00001, and one CPU thread. They train on LiDryer, FFCM1_22 and FFCM2_26. Each run freezes all rankings before matching them against Ethylene_30.

| Experiment | Run script | Exact duration | Duration selected by validation | Summary |
|---|---|---|---|---|
| 100 epochs | [run.py](100_epochs/run.py) | [100 epochs](100_epochs/outputs/) | [Same models](100_epochs/outputs/) | [CSV](100_epochs/summary.csv) |
| 500 epochs | [run.py](500_epochs/run.py) | [500 epochs](500_epochs/fixed_epochs/) | [Selected models](500_epochs/outputs/) | [CSV](500_epochs/summary.csv) |

Each fold trains for the entire budget. In `outputs/`, the final model trains from scratch on all source equations for the epoch count that maximizes mean validation average precision. If the selected duration differs from the budget, the script also saves full-duration refits under `fixed_epochs/`. The two sets of refits share the same fold histories. The five fold checkpoints are in `outputs/model_*/checkpoints/`.

## Run an experiment

Open either `100_epochs/` or `500_epochs/` in a terminal with the project Python environment active. Edit the `parameters` dictionary in that folder’s `run.py` and run the same command every time.

```bash
python run.py
```

| Goal | Setting in run.py |
|---|---|
| Train and evaluate both models | `"method": "both"`, `"stage": "all"` |
| Run one model | `"method": "I"` or `"method": "II"` |
| Inspect layers and parameter counts without writing outputs | `"describe": True` (set back to `False` to train) |
| Only prepare candidates, train, or evaluate saved weights | Set `"stage"` to `"prepare"`, `"train"`, or `"evaluate"` |
| Change the training budget | Edit `"epochs"`, `"folds"`, `"seed"`, `"learning_rate"` and `"weight_decay"` |
| Skip the additional full-duration refit | `"fixed_dir": None` |
| Change the summary cutoff | Include `"summary_k"` in `"recall_k"` |

Input paths are relative to `ML_reaction_prediction/`. Cache, output and summary paths are relative to the script. Existing model folders are archived under their respective `history/` directories when retraining. The supplied `run.log` files capture the initial runs.

## Network dimensions

Edit `num_gnn_layers`, `gnn_hidden_dim`, `molecular_mlp_hidden`, `molecular_embedding_dim` and `reaction_mlp_hidden` directly in the same dictionary. Both models use those dimensions and learn independent weights. The preview derives the layer sizes from the actual networks.

| Component | Model I | Model II |
|---|---|---|
| Atom states | 8 → 32 → 32 → 32 | 8 → 32 → 32 → 32 |
| Molecular MLP | 35 → 32 → 32 | 35 → 32 → 32 |
| Reaction MLP | 66 → 64 → 32 → 1 | 91 → 64 → 32 → 1 |

The [molecular encoder](../codebase/src/models/molecular_encoder.py) concatenates the atom state with three bond-specific neighbor sums, so each GNN linear layer takes four times the preceding atom width. The [ranker](../codebase/src/models/ranker.py) adds a molecule count to each side. Model II also uses [25 directional edit features](../codebase/src/chemistry/atom_mapping.py). To see how the weights update, see the [training loop](../codebase/src/training/trainer.py) and [ranking loss](../codebase/src/training/loss.py).

## Read the results

- **Full Hits@100** counts matches to the 217 reference equations in the first 100 of 7,275 candidates, including shared equations.
- **Unseen hits in the full top 100** counts how many of those matches were absent from the source mechanisms.
- **Discovery Hits@100** removes the 135 eligible source-listed equations first. It then counts matches to the 85 unseen reference equations in the first 100 of the remaining 7,140 candidates.
- Each model directory includes a `config.json` with the training budget in `epochs` and the actual refit duration in `selected_epoch`. The final weights are in `checkpoints/final_model.pt`.
