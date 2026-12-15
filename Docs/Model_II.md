# Model II (complete) — Bond changes and reaction-site multiplicity

Does adding bond changes and reaction-site multiplicity improve recovery of unseen equations over [Model I](Model_I.md)? Keep the same candidate pools and molecular GNN architecture. For every candidate, including unlabeled ones, compute **25 additional values per direction** from the molecular graphs on both sides.

![Model II appends 25 directional edit features to the two side embeddings, yielding 91 inputs to the scorer.](figures/model_II_overview.svg)

[Figure II.1 · Mermaid source](figures/model_II_overview.mmd)

## 1. Map atoms and count edits

1. Expand each stoichiometric copy into a separate [molecular graph](../species_dataset/species.yaml). Keep explicit H atoms. Join the graphs on each side without adding intermolecular bonds.
2. Form bond-order matrices $B_R$ and $B_P$ using 0 for no bond and 1, 2 or 3 for the RMG bond orders.
3. Match every atom to one atom of the same element on the opposite side. Keep all bijections $\pi$ that minimize the total bond-order change.

$$
D(\pi)=\sum_{i<j}\left|B_R(i,j)-B_P(\pi(i),\pi(j))\right|.
$$

4. Hold reactant atom indices fixed. For each optimal mapping, list the changed atom pairs with their old and new bond orders. Sort by atom pair and merge identical lists. The number of distinct lists gives the forward **reaction-site multiplicity** $m_{R\to P}$. Repeat with product indices fixed for $m_{P\to R}$. Count these lists before grouping edits by bond type.

![Minimum-cost atom mappings give 24 bond-change features and one log-transformed site count.](figures/model_II_mapping.svg)

[Figure II.2 · Mermaid source](figures/model_II_mapping.mmd)

### Worked check

For $\mathrm{CH_4+OH\rightarrow CH_3+H_2O}$, transferring one methane H to OH breaks one C–H bond and forms one O–H bond. The minimum cost is 2.

Each of the four methane H atoms gives a distinct forward edit list. Once the transferred H is fixed, relabeling the three H atoms in methyl ($3!$) or the two H atoms in water ($2!$) leaves that list unchanged. Thus $4\times3!\times2!=48$ optimal atom mappings give **4 forward choices**. In reverse, either water H can transfer, giving **2 reverse choices**. These counts estimate site multiplicity from the graphs.

![Abstracting any of the four equivalent methane H atoms gives the same products, CH₃ and H₂O.](figures/model_II_sites.svg)

[Figure II.3 · Mermaid source](figures/model_II_sites.mmd)

## 2. Encode and score

| Feature | Construction | Width |
|---|---|---:|
| Bond changes | Six unordered element pairs (H–H, H–O, H–C, O–O, O–C, C–C) × four changes (break, form, decrease, increase) | 24 |
| Reaction-site multiplicity | $\log(1+m_{R\to P})$ forward or $\log(1+m_{P\to R})$ in reverse | 1 |

For each edit, add the absolute order change to one bin. Use decrease or increase only when the bond exists on both sides. Average the 24 bins over distinct optimal edit lists to obtain $\overline{\Delta B}$, then append the site feature. Cache both directional vectors by canonical equation.

Each direction supplies **91 values** to the same nonlinear MLP $g$ (`91 → 32 → 1`). For the forward direction,

$$
x_{R\to P}=\left[\underbrace{z_R}_{33},\ \underbrace{z_P}_{33},\ \underbrace{\overline{\Delta B}_{R\to P}}_{24},\ \underbrace{\log(1+m_{R\to P})}_{1}\right].
$$

The last 25 values form $e_{R\to P}$. For the methane example, the final value is $\log 5$ forward and $\log 3$ in reverse. Swap the sides and use the reverse edit vector for the second score, then average both scores.

$$
s_{II}=\tfrac12\left[g(z_R,z_P,e_{R\to P})+g(z_P,z_R,e_{P\to R})\right].
$$

## 3. Run and compare

- **Mapping shortcut.** In this pool each H has at most one single bond. Enumerate C and O assignments. For each matched pair with $a$ and $b$ attached H atoms, preserve $\min(a,b)$ H bonds. Count all tied choices, treating H₂ pairs and isolated H separately. Check small cases by exhaustive enumeration.
- **Sanity checks.** Permuting atoms or molecules and reversing the equation must preserve the score. For `CH2(S) ↔ CH2`, there is one empty edit list. The spin inputs distinguish the states.
- **Training.** Fit from scratch on the same 169 positives and 4,143 unlabeled candidates. Reuse Model I’s folds, seeds and pairwise loss. Select the epoch on source validation folds independently.
- **How multiplicity enters training.** Keep one example per equation with the same loss weighting as in Model I. The network learns how the site count interacts with the bond changes and molecular features. A larger count carries no automatic ranking bonus.

![Model II precomputes edit features for every training candidate and uses the same pairwise ranking loss as Model I.](figures/model_II_training.svg)

[Figure II.4 · Mermaid source](figures/model_II_training.mmd)

- **Evaluation.** Rank the same 7,140 candidates from `Ethylene_30`. Report the change in Recall@100 on the 85 unseen channels, both subgroup scores and the recovered equations gained or lost in the top 100. Comparing Model I with complete Model II tests the **combined contribution** of bond changes and site multiplicity. It cannot isolate the effect of multiplicity alone.

![Model II maps the 7,140 candidates, scores both directions and evaluates Recall@100 on the 85 unseen reactions.](figures/model_II_testing.svg)

[Figure II.5 · Mermaid source](figures/model_II_testing.mmd)
