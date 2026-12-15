# Dec. 15th 
- The problem formulation and novelty can be seen [here](Docs/log.md)

### Idea for testing:
- Training source: Reactions in `FFCM1_22.yaml`, `FFCM2_26.yaml`, and `LiDryer.yaml`
- Target: Recover reactions in `Ethylene_30.yaml`
#### Statistics for the current testing
```
                Ethylene_30
              217 reactions
                    │
         ┌──────────┴──────────┐
         │                     │
    132 seen              85 unseen
     60.83%                 39.17%
                               │
                    ┌──────────┴──────────┐
                    │                     │
              Known species          New species
               6 reactions           79 reactions
```

<span style="color:red">In the first training task, we only consider reaction without three body</span> 
For example, $\mathrm{H+O_2+M\rightarrow HO_2+M}$ becomes $\mathrm{H+O_2\rightarrow HO_2}$. We will consider three-body reaction for the next training task. 

We should consider the reaction ranking or reaction scoring:
- input: complete candidate reaction
- output: reaction plausibility score
- atom conservation enforced 
- multiple reaction pathways: independently scored candidates

For example, for equations satisfy atom conservation, the neural network must learn why some transformations are more likely to appear in a combustion mechanism

|Reactants|Products|Training label|
|---|---|---|
|C₂H₄ + O|CH₃ + HCO|Positive|
|C₂H₄ + O|CH₂ + CH₂O|Positive|
|C₂H₄ + O|CH₂CO + H₂|Positive|
|C₂H₄ + O|CH₄ + CO|Unlabeled|
|C₂H₄ + O|C₂H₃ + OH|Unlabeled|
|C₂H₄ + O|C₂H₂ + H₂O|Unlabeled|
|C₂H₄ + O|CH₂(S) + CH₂O|Unlabeled|

### Question to be answered:
1. **How should we represent each molecular species?** Including formal charge, radical electrons, electronic states and bond information.
2. **How should we represent a complete reaction?** 
	1. **Variable molecularity**
	2. **Permutation invariance** — exchanging the order of reactants or products should preserve the prediction.
	3. **Stoichiometric multiplicity** — distinguish one molecule from two identical molecules.
	4. **Reaction reversal symmetry**
3. **How should we implement atom mapping efficiently and consistently?** Including equivalent mappings and minimum bond changes.

```
           Molecular graph
                  │
        ┌─────────┴─────────┐
        │                   │
    Node features       Bond features
      [N, 8]             [3, N, N]
        │                   │
        └─────────┬─────────┘
                  │
         Message passing 1
              [N, 32]
                  │
         Message passing 2
              [N, 32]
                  │
         Message passing 3
              [N, 32]
                  │
              Sum pool
                [32]
                  │
                  ├──── Spin multiplicity [3]
                  │
             Concatenate
                [35]
                  │
                 MLP
                  │
        Molecular embedding
                [32]
```

`species_dataset` is built

### Reaction models

| Model | Reaction representation                                                                |
| ----- | -------------------------------------------------------------------------------------- |
| I     | Stoichiometry-weighted sum of molecular GNN embeddings and molecule count on each side |
| II    | Model I plus atom-mapped bond changes and the number of equivalent ways to make them   |

### Reaction Training
- [method 1](Docs/Model_I.md)
- [method 2](Docs/model_II.md)

Mentioning of Degeneracy of reaction in RMG DOC: [`CH4 + OH -> H2O + CH3`](https://reactionmechanismgenerator.github.io/RMG-Py/users/rmg/database/kinetics.html#training-set-vs-rules)

### Loss Function

Train Model I and Model II independently with the same **pairwise logistic ranking loss**. Each model averages its forward and reverse scores to give one raw score $s_\theta(r)$ per equation. Model II uses reaction-site multiplicity as an input. Each equation still appears once and all pairs carry equal weight.

Let $P$ contain the equations listed in at least one training mechanism and $U$ contain the remaining balanced candidates in the fitting set. For each $p\in P$ and $u\in U$, we want $s_\theta(p)>s_\theta(u)$. Compare across the entire fitting set, even when the reactants differ.

$$
\mathcal{L}(\theta)=
\frac{1}{|P|\,|U|}
\sum_{p\in P}\sum_{u\in U}
\log\!\left(1+\exp\!\left[s_\theta(u)-s_\theta(p)\right]\right).
$$

The loss depends on the score difference. Two listed channels with the same reactants can both rank highly because the loss never compares them against each other.

| Listed score | Unlabeled score | Pair loss |
| -----------: | --------------: | --------: |
|            3 |               1 |     0.127 |
|            1 |               1 |     0.693 |
|            1 |               3 |     2.127 |

During five-fold cross-validation, form pairs only within the four fitting folds combined. For the final refit, score all 4,312 candidates once per epoch and reuse the scores for $169\times4{,}143=700{,}167$ comparisons.

#### PyTorch implementation

Pass raw scores and a Boolean mask identifying listed equations in the current fitting set.

```python
import torch.nn.functional as F

def ranking_loss(scores, positive_mask):
    scores = scores.reshape(-1)
    positive_mask = positive_mask.reshape(-1)
    s_p = scores[positive_mask]
    s_u = scores[~positive_mask]
    return F.softplus(s_u[None, :] - s_p[:, None]).mean()
```

**Limitation.** The loss can push valid reactions down the ranking. Six of the 85 unseen ethylene channels occur among the unlabeled training candidates. Keep target labels out of training and interpret the scores as relative rankings. Evaluate recovery with Recall@K.

### GNN plan
```
       Molecular graph
              │
    ┌─────────┴─────────┐
    │                   │
 Atom features     Bond features
    [N,8]            [3,N,N]
    │                   │
    └─────────┬─────────┘
              │
     Message passing × 3
           [N,32]
              │
        Sum pooling
            [32]
              │
              ├── Spin multiplicity [3]
              │
        Concatenation
            [35]
              │
       MLP 35 → 32 → 32
              │
     Molecular embedding
            [32]
```

### Stage Plan

Build one shared PyTorch codebase under `ML_reaction_prediction/codebase/`. Train [Model I](Docs/Model_I.md) and [Model II (complete)](Docs/Model_II.md) independently using the same candidate pools, GNN architecture, data splits, seeds, loss and evaluation procedure. The comparison measures the joint contribution of bond changes and reaction-site multiplicity.

#### Proposed directory structure

Keep the existing `mechanisms/`, `species_dataset/` and `Docs/` directories unchanged.

```text
codebase/
├── config.py
├── prepare_dataset.py
├── train_model_I.py
├── train_model_II.py
├── evaluate.py
├── compare_models.py
├── src/
│   ├── species_loader.py
│   ├── mechanism_parser.py
│   ├── reaction_generator.py
│   ├── atom_mapping.py
│   ├── reaction_features.py
│   ├── molecular_gnn.py
│   ├── model_I.py
│   ├── model_II.py
│   ├── loss.py
│   ├── trainer.py
│   └── evaluator.py
├── datasets/
│   ├── training/
│   ├── testing/
│   └── mapping_cache/
├── outputs/
│   ├── model_I/
│   ├── model_II/
│   └── comparison/
├── tests/
├── requirements.txt
└── README.md
```

#### Stage I — Prepare and verify the datasets

1. Reuse [the species loader](species_dataset/load_species.py) for the molecular graphs. Combine the reactive species from `LiDryer`, `FFCM1_22` and `FFCM2_26`. Use the `Ethylene_30` species inventory to build the target pool.
2. Read the three source mechanisms with Cantera. Cancel unchanged participants, including third bodies. Preserve stoichiometric coefficients and distinguish `CH2` from `CH2(S)`.
3. Enumerate one or two reactant molecules and one to three product molecules, counting repeats. Match elemental totals exactly. Sort molecules within each side and merge duplicate and reverse equations.
4. Assign training labels by matching candidates to the source equations. Keep mechanism membership and labels out of the GNN inputs. Save the target rankings before reading the target reaction labels.

| Consistency check                                    | Training union | Ethylene target |
| ---------------------------------------------------- | -------------: | --------------: |
| Reactive species                                     |             26 |              29 |
| Balanced candidates                                  |          4,312 |           7,275 |
| Listed equations in the respective mechanisms        |            169 |             217 |
| Candidates scored in the final fit or target ranking |          4,312 |           7,140 |
| Unseen reference equations for evaluation            |              — |              85 |

The training pool contains 169 positives and 4,143 unlabeled equations. Exclude the 135 source-listed equations that can be formed from the target inventory. Of these, 132 appear in the target reference, leaving $217-132=85$ unseen channels.

#### Stage II — Encode each species once per forward pass

Implement the [molecular encoder](#gnn-plan) in `molecular_gnn.py`. Use eight atom features, separate single, double and triple bond channels, three 32-channel message-passing layers, atom sum pooling, three spin indicators and a `35 → 32 → 32` molecular MLP.

For the full training pool, stack the 26 learned species embeddings in $H\in\mathbb{R}^{26\times32}$. Let $C_R,C_P\in\mathbb{R}^{4312\times26}$ hold the stoichiometric coefficients on each side. Compute all side embeddings together.

$$
Z_R=[C_RH,\ C_R\mathbf{1}],\qquad
Z_P=[C_PH,\ C_P\mathbf{1}].
$$

Each matrix has shape $4312\times33$. The last column counts molecules. Recompute $H$ on each forward pass so gradients reach the molecular GNN.

#### Stage III — Score complete reactions

| Model                                   | Input per direction                                               | Scoring MLP |
| --------------------------------------- | ----------------------------------------------------------------- | ----------- |
| [Model I](Docs/Model_I.md)              | Two 33-value side embeddings                                      | 66 → 32 → 1 |
| [Model II (complete)](Docs/Model_II.md) | The same embeddings, 24 bond-change values and one log site count | 91 → 32 → 1 |

Within each model, use the same scorer for both directions and average its two raw scores. Reversing an equation must preserve its final score.

**Model II only.** During dataset preparation, enumerate element-preserving carbon and oxygen assignments. Maximize retained hydrogen bonds for each assignment, handling H₂ and isolated H separately. Keep all minimum-cost mappings. With the starting atom indices fixed, merge identical bond-edit lists before counting the distinct choices $m$. Average the 24 bond-change bins over those lists and append $\log(1+m)$. Cache both directional vectors per canonical equation in `datasets/mapping_cache/`.

For $\mathrm{CH_4+OH\rightarrow CH_3+H_2O}$, verify a minimum cost of 2, 48 optimal atom mappings, four forward choices and two reverse choices. The site count enters the model as a feature. Each equation receives the same loss weighting.

#### Stage IV — Train both models

Use the [pairwise logistic ranking loss](#loss-function) in `loss.py`. Keep the initial settings in `config.py`.

| Setting | Initial value |
|---|---|
| Atom features / hidden width / embedding width | 8 / 32 / 32 |
| Message-passing layers and activation | 3 layers, ReLU |
| Optimizer and learning rate | Adam, $10^{-3}$ |
| Batch size and epoch limit | Full fitting set, up to 100 epochs |
| Validation and random seed | Five stratified folds, seed 42 |
| Epoch selection | Highest mean validation average precision |

Split by canonical equation and stratify by listed status. Save the splits for reuse. Rotate the validation fold, forming training pairs only within the other four folds. Select the epoch count independently for each model and refit from scratch on all 4,312 candidates for that many epochs. Freeze both models before target prediction.

#### Stage V — Evaluate ethylene recovery

Rank all 7,140 remaining candidates globally for each model. Save both complete rankings, then match them to the 85 unseen reference equations. Report average precision and Recall@K, with Recall@100 as the primary comparison in the model guides.

$$
\mathrm{Recall@}K=\frac{\text{unseen reference equations recovered in the top }K}{85}.
$$

| Metric | Expected recall under uniform random ranking |
|---|---:|
| Recall@50 | 0.70% |
| Recall@85 | 1.19% |
| Recall@100 | 1.40% |
| Recall@200 | 2.80% |
| Recall@500 | 7.00% |

Within each global top $K$, report recovery separately for the six channels that appeared as unlabeled training candidates and the 79 involving new species. Use 6 and 79 as the respective subgroup denominators. Identify which equations each model alone recovers.

#### Stage VI — Save results and compare models

Save the following files under each model’s output directory.

```text
outputs/model_I/                # Same layout for model_II/
├── best_model.pt
├── config.json
├── training_history.csv
├── cross_validation_results.csv
├── ranked_reactions.csv
├── recovered_reactions.csv
├── missed_reactions.csv
├── metrics.json
└── figures/
    ├── training_loss.png
    ├── validation_AP.png
    ├── recall_at_K.png
    └── score_distribution.png
```

Use `compare_models.py` to write a performance table, Recall@K curves with the random baseline, training and validation curves, subgroup results and the equations uniquely recovered by each model to `outputs/comparison/`.

#### Validation before formal training

- Check candidate counts, elemental balance, cancellation of third bodies and deduplication of reversed equations.
- Verify that permuting atoms, reordering molecules or exchanging reaction sides preserves scores. Check repeated species, the CO triple bond and formal charges, and the distinct spin inputs of `CH2` and `CH2(S)`.
- Compare the optimized atom mapper with exhaustive enumeration on small examples. Check that reversing an equation exchanges its directional edit vectors.
- Check the loss values and gradient directions against the examples above. Confirm that validation pairs stay out of fitting and target reaction labels stay out of training and ranking.

#### Implementation order and planned commands

Build and verify the dataset first. Implement the GNN and Model I, then test the shared training and evaluation pipeline. Add atom mapping and complete Model II next. Run the comparison after both models pass the checks.

Use the existing `MCTS-kinetic_reduction` Conda environment for initial testing. Record dependencies in `requirements.txt` and usage in `README.md`. Once implemented, run the following from `codebase/`.

```bash
python prepare_dataset.py
python train_model_I.py
python train_model_II.py
python evaluate.py
python compare_models.py
```

### Five-fold [cross-validation](https://ai.stanford.edu/~ronnyk/accEst.pdf) before the final fit

**Five-fold cross-validation** estimates how well a model ranks equations it did not see during fitting. We divide the source equations into five groups called folds. In each round, we train a fresh model on four folds and validate it on the fifth. Rotating the validation fold gives every equation one turn in validation and four in training. [Kohavi (1995, §2.2)](https://ai.stanford.edu/~ronnyk/accEst.pdf) describes this procedure and stratification.

**Why stratify?** Only 169 of our 4,312 candidates are listed in the source mechanisms. We distribute them across the folds so that each contains 33 or 34 listed reactions among 862 or 863 candidates. Models I and II use the same folds for a fair comparison.

**How long should each model train?** At each epoch, we compute average precision (AP) on each validation fold to measure how well the model ranks listed reactions above unlabeled candidates. Averaging the five scores makes the choice of training duration less dependent on any one split. For each model, we select the earliest epoch with the highest mean AP and train a fresh model on all 4,312 candidates for that many epochs.

The folds hold out equations, so the same species can appear in training and validation. We reserve the `Ethylene_30` reaction labels for the final recovery test, including a separate assessment of reactions involving new species.

| Training round | Fold 1        | Fold 2        | Fold 3        | Fold 4        | Fold 5        |
| -------------- | ------------- | ------------- | ------------- | ------------- | ------------- |
| Round 1        | 🟧 Validation | 🟦 Train      | 🟦 Train      | 🟦 Train      | 🟦 Train      |
| Round 2        | 🟦 Train      | 🟧 Validation | 🟦 Train      | 🟦 Train      | 🟦 Train      |
| Round 3        | 🟦 Train      | 🟦 Train      | 🟧 Validation | 🟦 Train      | 🟦 Train      |
| Round 4        | 🟦 Train      | 🟦 Train      | 🟦 Train      | 🟧 Validation | 🟦 Train      |
| Round 5        | 🟦 Train      | 🟦 Train      | 🟦 Train      | 🟦 Train      | 🟧 Validation |

### Ethylene reaction rankings

Each dot represents one balanced equation. The x-axis shows rank, with the highest score at rank 1. The y-axis shows the raw network score. The left panel enlarges ranks 1–600 of the **full ranking** shown on the right, which includes all 7,275 candidates. Dashed lines mark ranks 100, 200 and 500.

- **Red (135)** marks reactions listed in at least one training mechanism, including 132 also listed in `Ethylene_30`.
- **Green (85)** marks reactions listed only in `Ethylene_30`.
- **Grey (7,055)** marks reactions unlisted in all four mechanisms.

Click a plot to open its vector version.

#### 100 epochs, Models I and II

[![Reaction scores by rank for Models I and II after 100 epochs](experiments/100_epochs/test/results/figures/reaction_scores_100.png)](experiments/100_epochs/test/results/figures/reaction_scores_100.svg)

#### 242 epochs, Model I

In the 500-epoch experiment, five-fold cross-validation selected 242 epochs for Model I and 452 for Model II. Only Model I has a final fit at 242 epochs.

[![Reaction scores by rank for Model I after 242 epochs](experiments/500_epochs/test/results/figures/reaction_scores_242.png)](experiments/500_epochs/test/results/figures/reaction_scores_242.svg)

#### 500 epochs, Models I and II

[![Reaction scores by rank for Models I and II after exactly 500 epochs](experiments/500_epochs/test/results/figures/reaction_scores_500.png)](experiments/500_epochs/test/results/figures/reaction_scores_500.svg)

#### 2,000 epochs, Models I and II

Both models trained from scratch with seed 42 and the same source data, folds and architecture as before. The [ranking workbook](experiments/2000_epochs/test/results/Ethylene_30_rankings_2000_epochs.xlsx) shows the two exact 2,000-epoch fits first. The other sheets show the fits selected by five-fold cross-validation at 242 epochs for Model I and 726 for Model II.

[![Reaction scores by rank for Models I and II after exactly 2,000 epochs](experiments/2000_epochs/test/results/figures/reaction_scores_2000.png)](experiments/2000_epochs/test/results/figures/reaction_scores_2000.svg)

| Model at 2,000 epochs | Reference | Recall@100 | Recall@200 | Recall@500 | Recall@1,000 |
|---|---|---:|---:|---:|---:|
| I | All 217 | 30.0% | 61.8% | 90.3% | 94.9% |
| II | All 217 | 35.0% | 71.0% | 88.0% | 94.0% |
| I | Ethylene-only 85 | 18.8% | 42.4% | 75.3% | 87.1% |
| II | Ethylene-only 85 | 29.4% | 43.5% | 69.4% | 84.7% |

### Model I vs. Model II at equal training lengths

Both models rank all 7,275 candidates. At each cutoff $n$, the curves show the fraction of reference reactions in the top $n$. The tables give the corresponding counts. The right column counts only the 85 reactions absent from the three training mechanisms, keeping every candidate at its original rank.

[![Model I and Model II recall for all ethylene reactions and ethylene-only reactions after 100, 500 and 2,000 epochs](experiments/comparison/model_comparison.png)](experiments/comparison/model_comparison.svg)

After **500 epochs**, Model II recovered **80** ethylene reactions in its top 100 and Model I recovered **72**. Model II recovered 12 more reactions shared with training (65 vs. 53) and four fewer ethylene-only reactions (15 vs. 19). At the top 200, Model II led on both measures, including 30 ethylene-only reactions to Model I’s 27.

After **2,000 epochs**, Model II recovered **76** ethylene reactions in its top 100, including **25** ethylene-only reactions. Model I recovered **65** and **16**, respectively. By rank 500, Model I led on the ethylene-only subset with 64 hits to Model II’s 59. These results are for seed 42.

Run [`python compare_models.py`](experiments/compare_models.py) from `experiments/` to regenerate the figure and [comparison table](experiments/comparison/recall_comparison.csv) from the saved rankings.
