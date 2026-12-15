"""Prepare source data, train the networks and save checkpoints with python run.py."""
from study_api import run

parameters = {
    # Run both networks, or choose "I" or "II". Set describe=True for a preview.
    "method": "both",
    "stage": "train",           # Includes source preparation. Use "evaluate" separately.
    "describe": False,

    # Inputs are relative to ML_reaction_prediction/. Only sources supply training labels.
    "species": "species_dataset/species.json",
    "mechanisms": "mechanisms",
    "train_mechanisms": ("LiDryer", "FFCM1_22", "FFCM2_26"),
    "max_reactants": 2,         # After cancelling unchanged colliders
    "max_products": 3,

    # Molecular GNN. Each atom starts with H/O/C flags, charge, radical electrons,
    # lone pairs, degree/4 and bond-order sum/4. Each layer combines the atom
    # with single-, double- and triple-bond neighbor sums, then applies ReLU.
    "num_gnn_layers": 3,
    "gnn_hidden_dim": 32,       # Atom states 8 -> 32 -> 32 -> 32

    # Molecular MLP. Sum atom states and append three spin flags (35 -> 32 -> 32).
    "molecular_mlp_hidden": (32,),
    "molecular_embedding_dim": 32,

    # A side sums the embeddings with stoichiometric coefficients and adds the
    # molecule count. Model I uses both sides (66 -> 64 -> 32 -> 1).
    # Model II adds 24 mean bond changes and log(1 + distinct minimum edit
    # lists) per direction (91 -> 64 -> 32 -> 1). Average both directional scores.
    "reaction_mlp_hidden": (64, 32),

    # Full-batch Adam minimizes mean softplus(unlabeled score - listed score).
    # Refit at the earliest maximum of mean validation average precision.
    "epochs": 100,              # Maximum per fold
    "folds": 5,                 # Stratified by listed status
    "seed": 42,
    "learning_rate": 0.001,
    "weight_decay": 1e-5,

    # Local execution. One thread per process, with MPI detected under a launcher.
    "device": "cpu",            # cpu, auto, cuda, mps
    "threads": 1,
    "mpi": False,               # True requires a multi-process MPI launch

    # Results are relative to this run.py. Use None to skip the extra fixed refit.
    "output_dir": "outputs",
    "fixed_dir": "fixed_epochs",
    "cache_dir": "datasets",

    # Only used for a separate evaluation. Training never loads the target mechanism.
    "test_mechanism": "Ethylene_30",
    "recall_k": (50, 85, 100, 200, 217, 500),
    "plots": True,
    "summary_k": 100,
    "summary_file": "summary.csv",
}

run(__file__, parameters)
