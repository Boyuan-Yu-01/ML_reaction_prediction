# Training the reaction networks

Run `python run.py` from [100_epochs/](100_epochs/), [500_epochs/](500_epochs/) or [2000_epochs/](2000_epochs/) in the project Python environment. The default `"stage": "train"` prepares the source data, trains Models I and II from scratch and saves their checkpoints. Training ends before target preparation, ranking or testing.

All experiments use LiDryer, FFCM1_22 and FFCM2_26, seed 42, five identical stratified folds and the original network sizes. Each fold runs for the full budget. The final fit starts with new weights and uses all source equations for the earliest epoch with the highest mean validation average precision.

## Saved networks

| Training budget | Final models selected by cross-validation | Exact duration |
|---|---|---|
| [100 epochs](100_epochs/run.py) | [Model I](100_epochs/outputs/model_I/checkpoints/final_model.pt) and [Model II](100_epochs/outputs/model_II/checkpoints/final_model.pt) | Both selected 100 epochs |
| [500 epochs](500_epochs/run.py) | [Model I](500_epochs/outputs/model_I/checkpoints/final_model.pt) and [Model II](500_epochs/outputs/model_II/checkpoints/final_model.pt) | [Model I](500_epochs/fixed_epochs/model_I/checkpoints/final_model.pt) and [Model II](500_epochs/fixed_epochs/model_II/checkpoints/final_model.pt) |
| [2,000 epochs](2000_epochs/run.py) | [Model I, 242 epochs](2000_epochs/outputs/model_I/checkpoints/final_model.pt) and [Model II, 726 epochs](2000_epochs/outputs/model_II/checkpoints/final_model.pt) | [Model I](2000_epochs/fixed_epochs/model_I/checkpoints/final_model.pt) and [Model II](2000_epochs/fixed_epochs/model_II/checkpoints/final_model.pt) |

Each checkpoint contains the molecular GNN, molecular MLP, reaction MLP and the architecture needed to restore them. In each experiment folder, the files are organized as follows.

- `datasets/` holds the source inventory, candidates, labels, folds and atom-mapping cache.
- `outputs/model_I/` and `outputs/model_II/` hold five fold checkpoints, the final checkpoint, configuration, split assignments and training histories. The `selected_epoch` entry in `config.json` gives the final training duration.
- `fixed_epochs/` holds full-budget refits when cross-validation selects a shorter duration.

## Scoring Ethylene_30

Run `python run.py` inside [100_epochs/test/](100_epochs/test/run.py), [500_epochs/test/](500_epochs/test/run.py) or [2000_epochs/test/](2000_epochs/test/run.py) to evaluate the saved final models. The parent directories contain the training scripts. Each test script writes to its own `results/` folder.

[score_ethylene.py](score_ethylene.py) enumerates the 7,275 balanced candidates and calls [rank_target](../codebase/src/pipeline.py) with each final checkpoint. For reactants R and products P, the [reaction network](../codebase/src/models/ranker.py) computes the raw score as

$$s(R,P) = \frac{f(R,P) + f(P,R)}{2}.$$

The highest score gets rank 1. Canonical equation order breaks ties. The script reads the ethylene reference reactions only after all networks finish scoring.

$$\mathrm{Recall}@n = \frac{|\mathrm{Top}(n)\cap T|}{|T|}.$$

Both metrics use the same first n equations. Overall recall uses all 217 ethylene equations for T. Ethylene-only recall uses the 85 equations that none of the training mechanisms list. Overlapping equations keep their ranks.

The per-model CSVs contain the raw scores and membership labels. `recall.csv` gives the hit counts, denominators and fractions for each cutoff. The optional [Excel report](ranking_workbook.mjs) uses Node.js and `@oai/artifact-tool`. Close the output workbook before refreshing it.

## Reaction score plots

Run `python plot_rankings.py` from `experiments/` to redraw the PNG and SVG figures from the existing CSVs. Each test script also generates plots in `test/results/figures/` for its `plot_epochs`. Set `plot_epochs` to `()` and `excel` to `False` for CSV-only runs.

Each dot represents one equation. Red marks a listing in any training mechanism, including equations also in Ethylene_30. Green marks a listing in Ethylene_30 alone. Grey marks equations unlisted in all four mechanisms. Dashed lines mark ranks 100, 200 and 500. The table counts each group up to and including those ranks.

The plots show the first 600 ranks and the full ranking. Both models have final fits at 100, 500 and 2,000 epochs. With 500 epochs available, validation selected 242 epochs for Model I and 452 for Model II. With 2,000 available, it selected 242 and 726, respectively.

Run `python compare_models.py` from `experiments/` after scoring all three experiments. The [comparison figure](comparison/model_comparison.png), [vector version](comparison/model_comparison.svg) and [recall table](comparison/recall_comparison.csv) compare only fits of equal length. The [2,000-epoch workbook](2000_epochs/test/results/Ethylene_30_rankings_2000_epochs.xlsx) also includes the two validation-selected fits on separate sheets.

## Controls

Edit the `parameters` dictionary in the corresponding `run.py`. Choose `"method": "I"`, `"II"` or `"both"`. Set `"describe": True` to inspect network sizes without training. Use `"stage": "prepare"` for source preparation alone. A later `"stage": "evaluate"` run can load the saved models without retraining.

Input paths are relative to the project root. Output paths are relative to the script. Retraining archives previous model folders in `history/`.

## Network dimensions

Edit `num_gnn_layers`, `gnn_hidden_dim`, `molecular_mlp_hidden`, `molecular_embedding_dim` and `reaction_mlp_hidden` directly in the same dictionary. Both models use those dimensions and learn independent weights. The preview derives the layer sizes from the actual networks.

| Component | Model I | Model II |
|---|---|---|
| Atom states | 8 → 32 → 32 → 32 | 8 → 32 → 32 → 32 |
| Molecular MLP | 35 → 32 → 32 | 35 → 32 → 32 |
| Reaction MLP | 66 → 64 → 32 → 1 | 91 → 64 → 32 → 1 |

The [molecular encoder](../codebase/src/models/molecular_encoder.py) concatenates the atom state with three bond-specific neighbor sums, so each GNN linear layer takes four times the preceding atom width. The [ranker](../codebase/src/models/ranker.py) adds a molecule count to each side. Model II also uses [25 directional edit features](../codebase/src/chemistry/atom_mapping.py). To see how the weights update, see the [training loop](../codebase/src/training/trainer.py) and [ranking loss](../codebase/src/training/loss.py).
