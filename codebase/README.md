# Combustion reaction ranking

Run the two GNNs from this directory. They learn to rank atom-balanced equations from molecular graphs. Each final checkpoint can score a fresh C/H/O species pool without any reference reactions.

## Run locally

With the project environment active, edit the `parameters` dictionary in [run.py](run.py) and run the following command from `codebase/`.

```bash
python run.py
```

The default `"stage": "train"` prepares only the source mechanisms, trains the requested networks and saves checkpoints. Run `"stage": "evaluate"` separately when ready to test those checkpoints.

The local environment is `MCTS-kinetic_reduction`. For a fresh Python 3.12 environment, install `requirements.txt`. Keep `codebase/`, `mechanisms/` and `species_dataset/` as siblings for the benchmark.

| Task | Setting in run.py |
|---|---|
| Choose a model | `"method": "I"`, `"II"` or `"both"` |
| Select a stage | `"stage": "all"`, `"prepare"`, `"train"` or `"evaluate"` |
| Preview the networks without training | `"describe": True` |
| Train with different settings | Edit the layer sizes, epochs, folds, seed, learning rate or weight decay |
| Save the additional full-duration refits | `"fixed_dir": "fixed_epochs"` |
| Write a summary of the top predictions | `"summary_file": "summary.csv"` and `"summary_k": 100` |

The [runner](src/runner.py) reads the script settings and supports optional command-line overrides for existing jobs. Defaults for omitted API fields come from [config.py](config.py). Input files are relative to the project root. Output and cache paths in the dictionary are relative to `run.py`. Existing results are archived under `history/` on retraining. Use separate output and cache paths for concurrent runs. Run the test suite with `python -m pytest -q`.

## Use a trained model

```bash
python predict.py --checkpoint outputs/model_II/checkpoints/final_model.pt \
    --species ../species_dataset/species.yaml --pool Ethylene_30 \
    --top-k 217 --output predictions.csv
```

```python
from src.pipeline import ReactionPredictor

predictor = ReactionPredictor.load("outputs/model_II/checkpoints/final_model.pt")
predictor.load_species("../species_dataset/species.json", pool="Ethylene_30")
top = predictor.rank_reactions(top_k=217)
score = predictor.score_reaction({"CH4": 1, "OH": 1}, {"CH3": 1, "H2O": 1})
```

The API returns a list of `((side_a, side_b), score)` pairs. Each side is a tuple with repeated names for repeated molecules. Larger scores rank higher. Their absolute values have no kinetic or probability interpretation.

For a new inventory, omit `--pool` and supply a JSON or YAML file with a top-level `species` dictionary. Each entry uses the project's [graph schema](../species_dataset/README.md) with explicit hydrogens, eight atom features, directed bond pairs and spin indicators. A `train_input_representation` wrapper is optional. Mechanism labels are only needed for filtering by pool. The loader excludes inert N₂. Candidate enumeration and exact mapping are designed for small C/H/O molecules. Heavy-atom permutations grow factorially as carbon and oxygen counts increase.

## Run with MPI

Use a shared filesystem with the same project path and Python environment on each node. Load the site's MPI module and use a matching `mpi4py` build. In a fresh environment with MPI available, install `requirements-mpi.txt`. Check that the launcher reports the expected rank count.

```bash
mpiexec -n 3 python run.py --mpi --method both --device cpu --output-dir outputs/mpi
mpiexec -n 2 python predict.py --mpi --checkpoint outputs/mpi/model_II/checkpoints/final_model.pt \
    --species ../species_dataset/species.json --pool Ethylene_30 --top-k 217
```

For Slurm, submit [run_cluster.slurm](run_cluster.slurm) from this directory with `sbatch run_cluster.slurm both`. It requests two nodes, five CPU ranks per node and one thread per rank. The script uses `srun` with PMIx by default. Set `MPI_PLUGIN` to a supported plugin from `srun --mpi=list` and supply the site's account or partition flags if needed. For one method, five ranks suffice, for example `sbatch --nodes=1 --ntasks=5 run_cluster.slurm II`. Each job writes to `outputs/slurm-<job_id>/` and `datasets/slurm-<job_id>/`.

- MPI partitions uncached atom mapping, then assigns one intact fit per method and validation fold. Five folds give up to ten concurrent fits for both models. Each fit uses the exact full pairwise loss. Final refits use at most two ranks.
- Rank 0 gathers histories and selects epochs. It writes the comparison during evaluation. Each model or fold has one checkpoint writer. Standalone MPI prediction divides candidate blocks across ranks and writes one merged ranking.
- CPU is the MPI default. For explicit `--device cuda` use one rank per GPU with scheduler binding. A laptop CPU can be faster than MPI for small pools because of process startup costs.
- To reproduce the local consistency check, run `python tests/check_mpi.py --ranks 3 --epochs 100` outside a launcher on a host with `mpiexec` on PATH. This runs serial and MPI training from separate caches, checks weights and rankings, then repeats prediction from a checkpoint.

## What the experiment measures

| Component | Model I | Model II |
|---|---|---|
| Three message-passing layers | 8 → 32 → 32 → 32 | 8 → 32 → 32 → 32 |
| Sum atoms, append spin, apply MLP | 35 → 32 → 32 | 35 → 32 → 32 |
| Reaction MLP | 66 → 64 → 32 → 1 | 91 → 64 → 32 → 1 |

Each model trains its own weights. The [encoder](src/models/molecular_encoder.py) separates single, double and triple bonds. The [ranker](src/models/ranker.py) encodes each unique species once per forward pass, pools each side with coefficients and molecule count, and averages the two directional scores. Hidden layers use ReLU. Model II appends 24 bond-change values and the natural log of one plus the number of distinct minimum-cost edit lists in that direction. [The mapper](src/chemistry/atom_mapping.py) removes redundant product relabelings. Multiplicity enters as a feature with no automatic score bonus.

The source pool combines LiDryer, FFCM1_22 and FFCM2_26. Cantera provides net stoichiometry. Cancel unchanged participants, count repeated molecules and merge duplicates and reversals. Enumerate up to two reactants and three products. Of 4,312 candidates, 169 are source-listed and 4,143 unlabeled. The loss is mean softplus of the unlabeled score minus the listed score across all fitting pairs. A valid equation can be absent from the sources.

Use five identical stratified splits for both methods. Select each model's epoch by highest mean validation average precision (AP), breaking ties at the earliest epoch. Refit from scratch on all source candidates. The defaults use Adam, learning rate 0.001, weight decay 0.00001, up to 100 epochs and seed 42. In a separate evaluation, only the target inventory enters ranking. Both rankings are saved before accessing target reaction labels.

| Evaluation | Ranked candidates | Reference | Primary budget |
|---|---:|---:|---:|
| Full recovery | 7,275 | 217 | 217 |
| Unseen recovery | 7,140 | 85 | 85 |

Full recovery includes 132 shared channels. For discovery, remove all 135 eligible source-listed equations and rerank. Six of the 85 unseen channels were unlabeled during fitting. The other 79 involve new species. Each subgroup uses its own denominator within the same global top K. AP groups tied scores, while Recall@K breaks ties by canonical equation.

## Files to inspect

- `datasets/` holds the source inventory, candidate equations, splits, source label cache and atom-mapping cache.
- `outputs/model_I/` and `outputs/model_II/` contain five fold checkpoints, `checkpoints/final_model.pt`, `config.json`, `splits.csv`, training loss and validation histories.
- A separate evaluation writes the target rankings, embeddings, recovery tables, metrics and optional plots. When both models are evaluated, `outputs/comparison/` contains their comparison.
