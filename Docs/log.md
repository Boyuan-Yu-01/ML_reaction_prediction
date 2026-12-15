# Reconstructing combustion reaction networks from predicted species pools

**12 December 2026 · Research log · Initial formulation**

## Research question

> Given only the species pool predicted for an unseen fuel, how many of its reference reaction channels can a graph neural network trained on other fuels recover within a fixed budget of $K$ proposed equations?

Our previous project asks which molecular species belong in a combustion system. This project asks **which of those species react together and what they form**. We take the species pool as fixed during reconstruction. We supply no reactant pairs, seed reactions, or reaction templates from the target mechanism.

**Working hypothesis.** At a fixed budget of candidate equations, a model that evaluates both sides of each reaction together will recover more unseen, fuel-specific channels than a model that predicts products from reactants and then filters the products against the same pool. We will test whether this advantage persists when the species discovery model misses intermediates or includes extra species.

## What the model predicts

For example, FFCM-2 lists three channels for the same reactants in reactions 16–18.

| Reactants | Products |
|---|---|
| H + HO₂ | H₂ + O₂ |
| H + HO₂ | 2 OH |
| H + HO₂ | H₂O + O |

The model must identify H and HO₂ as reaction partners among all species in the pool and allow all three channels to rank highly. A single link between two species loses the identities and multiplicities of the other participants.

Let $S=\{G_1,\ldots,G_n\}$ be the input species graphs. Preserve molecular connectivity, bond orders, radical sites and electronic states where available. Let $\mathbf c_i$ count the atoms of each element in $G_i$. Represent a candidate equation by two vectors of nonnegative integer coefficients, $\boldsymbol\alpha$ and $\boldsymbol\beta$.

$$
r:\quad \sum_i \alpha_i G_i \rightleftharpoons \sum_i \beta_i G_i,
\qquad
\sum_i \alpha_i\mathbf c_i = \sum_i \beta_i\mathbf c_i .
$$

1. **Enumerate balanced candidates.** Initially allow one or two molecules per side, including repeated species. Group possible sides by total elemental composition, then pair distinct sides within each group. Cancel unchanged participants, including colliders, and count duplicates and reverse equations once.
2. **Rank whole equations.** Encode each species with a shared GNN. Combine its embeddings on each side while preserving stoichiometric coefficients. Score each equation with $s_\theta(r)$, invariant to species order and exchange of the two sides. Return the top $K$ equations across the entire pool.
3. **Interpret the score.** The initial target is recovery of channels listed in a reference mechanism. Several mechanisms can share a species pool. Unlisted equations remain unlabeled. Establishing that a proposed channel is elementary or carries significant flux requires independent chemical and kinetic evidence.

The first study concerns network structure. Directionality, third-body efficiencies, pressure dependence, rate coefficients and reaction flux are separate prediction tasks.

## Proposed novelty and prior work

**The contribution to test is whether joint scoring of complete equations improves transfer to unseen fuels when both sides must come from an independently predicted, potentially incomplete species pool.** Species-first enumeration and GNN reaction prediction each have clear precedents.

| Prior work | Overlap and implication for this study |
|---|---|
| [Tsang & Hampson (1986), §1.2](https://srd.nist.gov/jpcrdreprint/1.555759.pdf#page=3) | Started from 25 methane combustion species and considered reactant pairs and unimolecular decomposition. The species-first strategy has a long history in combustion. |
| [MECHGEN (2002)](https://pubmed.ncbi.nlm.nih.gov/11911688/) and [HiPRGen (2023)](https://pubs.rsc.org/en/content/articlehtml/2023/dd/d2dd00117a) | Generated and filtered balanced reactions from supplied species. Enumeration provides our candidate set. |
| [Margraf & Reuter (2019)](https://doi.org/10.1021/acsomega.8b03200) and [Stocker et al. (2020)](https://doi.org/10.1038/s41467-020-19267-x) | Constructed reaction networks using graph rules and later used learned reaction energies to screen reaction space. Our target is recovery of complete reference equations across fuels. |
| [Tavakoli et al. (Baldi group) (2025)](https://doi.org/10.1021/acs.jcim.4c01901) and [Du et al. (2026 preprint)](https://doi.org/10.26434/chemrxiv.15010767/v2) | Learned radical interactions or bond changes. Du also selects reactant combinations from an evolving combustion pool and can introduce species. This motivates a direct comparison with reactant-conditioned prediction under the same pool constraint. |

These studies support a comparative research question. A claim of priority would require a broader literature review.

## Preliminary check against FFCM-2

We counted distinct balanced equations using the rules above and matched them to the [local FFCM-2 mechanism](../../GNN/GNN_discover_species/2_stage_training_methane/self_improving/FFCMII.yaml).

| Species pool | Species | Balanced candidates | Matching reference equations | Match fraction |
|---|---:|---:|---:|---:|
| Round 1 | 40 | 2,790 | 275 | 9.86% |
| [Round 8](../../GNN/GNN_discover_species/self_updating/self_updating_cluster2_5/output_two_phase/round_008/datasets/positive_species.json) | 64 | 12,206 | 510 | 4.18% |
| Round 8 with CO added manually | 65 | 12,894 | 563 | 4.37% |

Two independent limits are visible. Adding CO alone makes **53 more reference equations** accessible. Holding the 64 species fixed, the two-molecule limit excludes **59 of 569** reference equations whose participants are all present. Even a perfect ranker cannot recover these omitted candidates.

The [round 8 validation summary](../../GNN/GNN_discover_species/self_updating/self_updating_cluster2_5/output_two_phase/round_008/validation/summary.json) records 62 given species and two newly accepted species. These counts establish the size of the search problem. They provide no estimate of blind prediction accuracy.

## Experiment that would establish the contribution

- **Hold out a fuel system.** Keep the target mechanism out of training and validation for both models. Group duplicate and reverse equations across datasets. Evaluate unseen fuel-specific channels separately from shared H/O and small-molecule chemistry.
- **Vary the species pool.** First use the reference species to isolate ranking quality. Then use the upstream model's predictions without reference-based filtering. Remove or add species in controlled tests to measure sensitivity.
- **Compare at the same global budget.** Include a simple bond-change heuristic, [RMG reaction-family rules](https://doi.org/10.1021/acs.jcim.6c02215) without target-library lookups, and a reactant-conditioned model run over every allowed reactant combination. Apply the same pool and size limits to all methods. Choose $K$ on validation fuels before testing.
- **Separate missed species from ranking errors.** For the held-out reference equations, report the fraction whose participants are present, the fraction that also satisfy the size limit, and recall among those eligible equations at $K$. Report overall recall using all held-out equations as the denominator.

Let $R$ be the held-out reference equations, $E \subseteq R$ the eligible equations, and $T_K$ the top $K$ proposals. For a nonempty eligible set,

$$
\underbrace{\frac{|T_K \cap R|}{|R|}}_{\text{overall recall}}
=
\underbrace{\frac{|E|}{|R|}}_{\text{candidate coverage}}
\times
\underbrace{\frac{|T_K \cap E|}{|E|}}_{\text{ranking recall}} .
$$

The strongest evidence would be higher overall recall on unseen fuel-specific reactions at the same $K$ using the predicted pool. If an advantage appears only with the reference pool, the next experiment should identify which missing species account for the loss.
