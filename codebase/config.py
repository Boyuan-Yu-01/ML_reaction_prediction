"""Shared defaults. Paths are relative to this file, independent of launch directory."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
SPECIES = PROJECT / "species_dataset" / "species.json"
MECHANISMS = PROJECT / "mechanisms"
TRAIN_MECHANISMS = ("LiDryer", "FFCM1_22", "FFCM2_26")
TEST_MECHANISM = "Ethylene_30"
MAX_REACTANTS = 2
MAX_PRODUCTS = 3

GNN_HIDDEN_DIM = 32
NUM_GNN_LAYERS = 3
MOLECULAR_EMBEDDING_DIM = 32
MOLECULAR_MLP_HIDDEN = (32,)
REACTION_MLP_HIDDEN = (64, 32)

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
MAX_EPOCHS = 100
NUM_FOLDS = 5
RANDOM_SEED = 42
DEVICE = "auto"
RECALL_K = (50, 85, 100, 200, 217, 500)
SAVE_PLOTS = True


def architecture(method):
    return dict(method=method, hidden=GNN_HIDDEN_DIM, layers=NUM_GNN_LAYERS,
                embedding=MOLECULAR_EMBEDDING_DIM, molecular_hidden=MOLECULAR_MLP_HIDDEN,
                reaction_hidden=REACTION_MLP_HIDDEN)
