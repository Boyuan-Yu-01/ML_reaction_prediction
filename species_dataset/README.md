# Molecular inputs for the combustion GNN

[species.yaml](species.yaml) groups the three representations under each mechanism label. The original [species.json](species.json) supplies the same graph inputs in its existing format. The four gas phases contain 33 distinct species and 130 atoms, including explicit hydrogens. N₂ is the only species with zero net change in every reaction across all four mechanisms.

| YAML field for each species | Contents | Separate file |
|---|---|---|
| `InChI_representation` | Original Stanford FFCM-2 identifier in `ffcm2` | [InChI_representation.tsv](InChI_representation.tsv) |
| `RMG_representation` | Multiline adjacency list, including multiplicity and electronic assignments | [RMG_representation.txt](RMG_representation.txt) |
| `train_input_representation` | Atom order, X, directed edges, bond features and spin | [train_input_representation.tsv](train_input_representation.tsv) contains the atom rows of X |

## Mechanism coverage

| Mechanism | All species | Net-reactive species |
|---|---:|---:|
| LiDryer | 9 | 8 |
| FFCM1_22 | 22 | 21 |
| FFCM2_26 | 26 | 25 |
| Ethylene_30 | 30 | 29 |
| Unique across all four | 33 | 32 |

## Reading one species

Run these examples from the dataset directory. The YAML example uses PyYAML.

```python
from pathlib import Path
import yaml

data = yaml.safe_load(Path("species.yaml").read_text(encoding="utf-8"))
co = data["species"]["CO"]
print(co["InChI_representation"]["ffcm2"])
print(co["RMG_representation"])
print(co["train_input_representation"]["X"][0])  # Carbon, RMG atom 1
```

Reading the original JSON requires only Python.

```python
import json
from pathlib import Path

data = json.loads(Path("species.json").read_text(encoding="utf-8"))
co = data["species"]["CO"]
print(co["inchi_ffcm2"])
print(co["rmg_adjacency_list"])
print(data["node_features"])
print(co["X"][0])  # Carbon, RMG atom 1
```

## What the RMG graph adds

[Standard InChI](https://www.inchi-trust.org/technical-faq/) records structure and net charge. It does not distinguish spin states or uniquely preserve a particular assignment of bond orders and charges to atoms. An [RMG adjacency list](https://reactionmechanismgenerator.github.io/RMG-Py/reference/molecule/adjlist.html) specifies a formal graph with multiplicity, unpaired electrons (`u`), lone pairs (`p`), formal charge (`c`) and bond types (`S`, `D`, `T`).

| Species | Standard InChI | RMG information used by the model |
|---|---|---|
| CH₂ | `InChI=1S/CH2/h1H2` | Triplet, carbon `u2 p0` |
| CH₂(S) | `InChI=1S/CH2/h1H2` | Singlet, carbon `u0 p1` |
| CO | `InChI=1S/CO/c1-2` | Triple bond, C⁻ and O⁺, one lone pair per atom |

Stanford marks the singlet with an additional `SINGLET_` prefix. The YAML keeps only the `ffcm2` identifier, including that prefix for `CH2(S)`. The JSON and TSV retain both forms.

## Training inputs

The [NumPy loader](load_species.py) defaults to JSON. Use `load_graphs(path="species.yaml")` to read the combined YAML with PyYAML. Both return three float32 arrays per molecule. For a molecule with N atoms, the shapes are `X[N, 8]`, `bonds[3, N, N]` and `spin[3]`. Each bond appears in both directions. The channel order is single, double, triple. The spin order is singlet, doublet, triplet.

```python
from load_species import load_graphs

all_species = load_graphs()  # 33 including N2
train = load_graphs(["LiDryer", "FFCM1_22", "FFCM2_26"], net_reactive_only=True)
target = load_graphs("Ethylene_30", net_reactive_only=True)
X, bonds, spin = train["C2H4"]
assert (X.shape, bonds.shape, spin.shape) == ((6, 8), (3, 6, 6), (3,))
assert (len(train), len(target)) == (26, 29)
```

The six species found only in the target are `CH`, `C2H`, `HCCO`, `CH3CO`, `PC3H4` and `C3H3`. These filters select species inventories. Construct reaction training labels separately from the three source mechanisms. Keep source membership, species names, identifiers, row numbers and provenance out of the model features.

### Atom order and features

`X[i]` is the vector for `symbols[i]` and atom number `i + 1` in the included RMG list. The order preserves the original 32 GNN graphs. Each source record maps these indices back to the original RMG library atom numbers. InChI atom numbering is independent.

| X column, starting at 0 | Feature | Value |
|---|---|---|
| 0 | is_H | 1 for hydrogen |
| 1 | is_O | 1 for oxygen |
| 2 | is_C | 1 for carbon |
| 3 | formal_charge | Signed RMG c |
| 4 | radical_electrons | RMG u |
| 5 | lone_pairs | RMG p |
| 6 | degree_over_4 | Number of bonded neighbors divided by 4 |
| 7 | bond_order_sum_over_4 | Sum of incident bond orders divided by 4 |

For CO the carbon row is `[0, 0, 1, -1, 0, 1, 0.25, 0.75]`. It has one neighbor and a triple bond. For N₂ each nitrogen is labeled `N` and has row `[0, 0, 0, 0, 0, 1, 0.25, 0.75]`. All three H/O/C flags are zero because the current eight-column design has no nitrogen indicator. Use `net_reactive_only=True` for the current reaction-ranking task. Add an explicit nitrogen indicator before extending this design to reactive nitrogen chemistry.

For sparse models, `edge_index` gives zero-based source and destination arrays of shape [2, E] and `edge_attr` gives E rows of three bond indicators. There are 97 distinct bonds and 194 directed edges across the inventory. Atomic H and O have empty edge arrays. Reshape their empty edge attributes to [0, 3].

## Chemical identity and provenance

- [Stanford FFCM-2](https://web.stanford.edu/group/haiwanglab/FFCM2/docs/TrialModel/Species/) supplies the chemical names and `inchi_ffcm2` verbatim. The standard `inchi` field omits Stanford's `SINGLET_` prefix on `CH2(S)`. Use mechanism labels as keys because `CH2` and `CH2(S)` share one Standard InChI but have different spin and carbon electron assignments.
- The [RMG database](https://github.com/ReactionMechanismGenerator/RMG-database/tree/2cb99fa455b0cd65663bb85e84ecde81b38bf1bd) supplies the 32 reactive graphs and [N₂](https://github.com/ReactionMechanismGenerator/RMG-database/blob/2cb99fa455b0cd65663bb85e84ecde81b38bf1bd/input/kinetics/libraries/Klippenstein_Glarborg2016/dictionary.txt#L33-L35). YAML source links are under `sources.rmg_entries`. Each JSON record also indicates whether the source specifies multiplicity or uses the [RMG default](https://reactionmechanismgenerator.github.io/RMG-Py/reference/molecule/adjlist.html).
- Triplet O₂ uses the RMG single edge and one unpaired electron per O. HCCO and C₃H₃ retain the selected resonance forms. Local counts describe the chosen formal graphs. Keep these conventions consistent when calculating bond edits.
- Cantera verified mechanism membership, composition and net participation. The atom vectors and edge arrays were checked against every RMG graph. RDKit regenerated all 33 Standard InChIs from the model inputs with explicit H and `-DoNotAddH`. This verifies the structural identifiers. The spin assignments come from the RMG records.
