# Model I — Rank reactions from molecular graphs

**Model I is the baseline.** It ranks balanced equations using molecular structure and stoichiometry. The scorer receives **66 values**, 33 per side. It scores each equation independently so several channels with the same reactants can rank highly.

Both models encode molecular spin multiplicity and count repeated molecules. Only [Model II (complete)](Model_II.md) maps atoms across the equation to extract bond changes and reaction-site multiplicity.

![Model I pools H and HO₂ on one side and two OH molecules on the other, then averages scores for both orders.](figures/model_I_overview.svg)

[Figure I.1 · Mermaid source](figures/model_I_overview.mmd)

## 1. Build the candidate pools

- Call [`load_graphs`](../species_dataset/load_species.py) with `net_reactive_only=True`. Combine `LiDryer`, `FFCM1_22` and `FFCM2_26` for training. Use only the `Ethylene_30` species inventory to generate test candidates.
- Read the [source mechanisms](../mechanisms/) with Cantera. Take products minus reactants to cancel unchanged participants, including colliders. Preserve coefficients and distinguish `CH2` from `CH2(S)`.
- Enumerate 1–2 reactants and 1–3 products, counting repeats. Pair sides with equal elemental totals and no shared species. Sort within each side, then sort the two sides to merge duplicate and reverse equations.

| Pool               | Reactive species | Balanced equations | Use                                                       |
| ------------------ | ---------------: | -----------------: | --------------------------------------------------------- |
| Training union     |               26 |              4,312 | 169 listed positives and 4,143 unlabeled candidates       |
| Ethylene inventory |               29 |              7,275 | Remove 135 training equations, then rank 7,140 candidates |

Of the 135 training equations possible in the target inventory, 132 appear in the target mechanism. This leaves **217 − 132 = 85** target channels to recover.

## 2. Score one equation

![The shared GNN encodes atoms and bonds, pools atom vectors and appends spin to produce 32 values per species.](figures/model_I_encoder.svg)

[Figure I.2 · Mermaid source](figures/model_I_encoder.mmd)

1. **Encode each species once per forward pass.** Start from eight atom features. Apply three 32-channel message-passing layers with separate neighbor sums for single, double and triple bonds. Sum atom embeddings, append the three spin indicators and apply a shared nonlinear MLP (`35 → 32 → 32`) to obtain $h_i$.
2. **Pool each side.** For stoichiometric coefficients $c_i$, concatenate the weighted sum and the molecule count. Each side has 33 values.

$$
z(c)=\left[\sum_i c_i h_i,\ \sum_i c_i\right].
$$

For $\mathrm{H+HO_2\rightarrow 2OH}$, the sides are $[h_{\mathrm H}+h_{\mathrm{HO_2}},2]$ and $[2h_{\mathrm{OH}},2]$. The final $2$ in each vector counts molecules. The coefficient in $2h_{\mathrm{OH}}$ counts the two copies of OH in the sum.

3. **Score both orders.** Concatenate the two side vectors in each order and apply the same nonlinear MLP $g$ (`66 → 32 → 1`). Average its outputs so reversing the equation preserves the score.

$$
x_{R\to P}=\left[\underbrace{z_R}_{33},\ \underbrace{z_P}_{33}\right].
$$

$$
s_I=\tfrac12\left[g(z_R,z_P)+g(z_P,z_R)\right].
$$

## 3. Proposed training and evaluation for both models

- Split the 4,312 training candidates into five folds by canonical equation, stratified by listed status. Rotate the validation fold. Reuse the same splits and random seeds for Model II (complete).
- For each epoch, score the four fitting folds and minimize the mean $\mathrm{softplus}(s_u-s_p)$ over every listed–unlabeled pair $(p,u)$ in those folds. Use Adam at $10^{-3}$ for up to 100 epochs.
- Select the epoch with the highest mean validation average precision. Refit on the full training union for that many epochs. Freeze the model before scoring the target inventory.

![Model I learns to rank listed equations above unlabeled candidates using a pairwise loss.](figures/model_I_training.svg)

[Figure I.3 · Mermaid source](figures/model_I_training.mmd)

- Save the global ranking before matching target labels. Report **Recall@100 = unseen hits in the top 100 / 85**. Break out the 6 channels present as unlabeled training candidates and the 79 involving new species.

![Model I ranks 7,140 candidates and checks the top 100 against 85 unseen ethylene reactions.](figures/model_I_testing.svg)

[Figure I.4 · Mermaid source](figures/model_I_testing.mmd)
