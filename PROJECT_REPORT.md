# MaterialFinal research report

## Aim and scope

MaterialFinal ranks known superconducting compositions for transmon capacitor electrodes and proposes compositions or crystal structures for follow-up. Each proposal should carry its predicted properties, the evidence supporting them, and the checks that remain. The application is the transmon capacitor pads. A usable electrode must also meet requirements for film growth, interfaces and microwave loss.

The completed work includes a baseline machine-learning pipeline, a composition-level ranking and proposal workflow, and a density functional theory (DFT) study of one Ti–Nb–N ordering. The [prototype shortlist](results/electrode_prototype/proposed_compositions.csv) and [full screening results](results/electrode_screening/) expose the evidence for each candidate.

## Dataset and screening population

The [UCI Superconductivity dataset](https://archive.ics.uci.edu/dataset/464/superconductivty+data) provides elemental descriptors and reported superconducting transition temperatures, with formulas available in the companion file. The archived input contains **21,197 records**. Normalizing formulas to elemental fractions gives **15,164 distinct compositions** for composition-level screening. These counts describe measurements and formula ratios, respectively. The dataset does not resolve a distinct physical sample or crystal phase for every row.

Equivalent ratios and formula reorderings are grouped. The screening table retains the number of observations and minimum, median and maximum reported temperatures per group. Repeated formulas can represent differing samples, phases, processing conditions or reporting. The dataset generally cannot identify the cause of a particular spread. The composition screen uses the grouped collection, with separate eligibility and coverage rules for ranking and estimating a new formula. [Archived input](results/rankings/full_ranking.csv) · [Grouped results](results/electrode_screening/known_compositions.csv)

## Model and how it works

### Original supervised model

The original pipeline loads the UCI descriptors, adds 23 engineered features to the 81 input descriptors, and uses a 70/15/15 temperature-stratified row split. Its base models are a Random Forest and a neural network. Out-of-fold training produces a 33-column input for the stacking models, consisting of one forest prediction and a 32-dimensional neural network embedding. XGBoost and ridge regression are evaluated as the second-stage models. The pipeline also computes SHAP explanations for the forest and a heuristic suitability score from temperature and composition-derived proxies.

The archived run reports test R² of 0.9080 and MAE of 6.11 K for the standalone forest. Ridge stacking scored 0.9053 and 6.89 K, and XGBoost stacking scored 0.8785 and 8.64 K. These are row-split results. Equivalent formulas can cross that split, so the figures provide limited evidence for prediction on unseen compositions. SHAP describes model behavior, and the suitability proxies have no direct calibration to device loss or coherence. [Original pipeline](run_pipeline.py) · [Architecture and reported evaluation](README.md#3-pipeline-architecture)

### Composition-level predictor and decision rule

1. **Generate proposals.** Substitute metals at selected fractions in rocksalt nitride or body-centered cubic alloy templates. Exclude ratios already present in the input and save an idealized starting geometry where applicable.
2. **Find local evidence.** Select the three closest grouped compositions with the same element set. Distance is half the sum of the absolute differences in atomic fractions. All three neighbors must fall within a distance of 0.08.
3. **Estimate or abstain.** Average the three median temperatures with inverse-distance weights. If coverage is insufficient, leave the estimate blank. Use the 90th percentile of absolute held-out errors from an applicable validation group to give an empirical error range around the estimate.
4. **Rank.** Evaluate the temperature margin against 0.15 K, ten times the assumed 15 mK operating temperature. Use the observed range for known materials and the empirical range for proposals. Within each margin category, rank by compositional similarity to Al, Nb, Ta, TiN or NbN. Similarity represents chemical proximity. The rule gives no extra score for higher temperature after the margin is met.

Five-fold cross-validation holds out exact composition groups. The table compares the predictor with the same-element-system median baseline on the subset where the predictor returned a temperature.

| Held-out group | Estimated / total | Predictor MAE | Baseline MAE |
|---|---:|---:|---:|
| All compositions | 8,973 / 15,164 | 5.61 K | 9.51 K |
| Nitrogen-containing | 84 / 245 | 1.73 K | 2.27 K |
| Reported temperature ≤10 K | 2,125 / 5,740 | 2.32 K | 4.53 K |
| Proposed nitride element systems | 1 / 24 | 3.67 K | 0.92 K |

The low coverage in the proposed nitride systems limits conclusions about those families. The three Ti–Nb–N proposal ranges therefore use the broader nitrogen-containing error scale of 3.29 K. These are empirical ranges without a per-formula coverage guarantee. [Screening implementation](run_electrode_screening.py) · [Validation output](results/electrode_screening/validation.json)

## What we proposed

The prototype replaced 10%, 15% and 20% of the Ti sites in rocksalt TiN with Nb. The full workflow generated **28** ratios absent from the input dataset across the implemented nitride and alloy templates. **Four** met the predictor's neighbor requirement. Every proposed ratio has a starting structure, and all three prototype ratios had sufficient support for a temperature estimate.

| Nb fraction on metal sites | Candidate | Estimated transition temperature | Empirical range | Structural evidence |
|---:|---|---:|---:|---|
| 10% | Ti₀.₉Nb₀.₁N | 7.24 K | 3.95–10.54 K | Starting structure |
| 15% | Ti₀.₈₅Nb₀.₁₅N | 8.62 K | 5.33–11.91 K | Starting structure |
| 20% | Ti₀.₈Nb₀.₂N | 11.01 K | 7.72–14.30 K | DFT for a separate ordered structure at this ratio |

The **11.01 K** estimate used the grouped measurements nearest the nominal 20% ratio, including Ti₀.₇₅Nb₀.₂₅N₀.₉₈ at 10.50 K, Ti₀.₇₄₄Nb₀.₂₅₆N₀.₈₈ at 14.72 K, and Ti₀.₉Nb₀.₁N₀.₉₈ at 6.48 K. The substitution rule generated the proposal and the local interpolation estimated its temperature. [Prototype evidence and neighbors](results/electrode_prototype/proposed_compositions.csv) · [Full proposal list](results/electrode_screening/proposed_compositions.csv)

## Structure search and DFT results

The supplied Materials Project Ti–Nb–N search showed three structures of TiNbN₂, a 50% Nb composition on the metal sites. Their displayed energies above hull were 86, 94 and 110 meV/atom. We used the lowest reported entry, trigonal mp-1216799, as a starting structure for a competing phase. The database values served as context. The energy comparisons below use energies calculated consistently within each run series. [Transcribed search results](data/materials_project_ti_nb_n_screenshot.json)

The compact 20% model has four Ti, one Nb and five N atoms. Its Nb arrangement differs from the original 40-atom prototype structure. The pilot CP2K comparison held all cells fixed and gave −35.35 meV/atom relative to the two constrained rocksalt endpoints. The later Quantum ESPRESSO study changed the numerical method and allowed the structures to relax. It also added hexagonal NbN and trigonal TiNbN₂. The change in the result reflects several changes in the setup. [CP2K inputs and result](results/electrode_prototype/dft_compact/)

The archived Quantum ESPRESSO study contains **23 calculations** using PBE and GBRV ultrasoft pseudopotentials. It relaxes atomic positions and cell vectors, checks denser electronic sampling, and compares equal Ti, Nb and N counts. Positive values below mean the competing mixture has lower calculated energy.

| Reference mixture | Refined geometry on 5³ candidate mesh | Same geometry on 6³ candidate mesh |
|---|---:|---:|
| 4 TiN + rocksalt NbN | +0.96 meV/atom | −6.72 meV/atom |
| 4 TiN + hexagonal NbN | +35.27 meV/atom | +28.43 meV/atom |
| 3 TiN + trigonal TiNbN₂ | +6.68 meV/atom | −1.20 meV/atom |

The hexagonal NbN mixture remained lower in energy at every tested sampling level. The other two comparisons changed sign. The remaining stress on the finer grid and the limited set of phases constrain the interpretation. This is evidence against equilibrium bulk stability for the **tested ordering**. An exact convex hull, alternative orderings, and thin-film stability remain open. The DFT calculations evaluated structural energetics. Experimental transition temperature and microwave loss remain unverified. [Methods and input archive](results/electrode_prototype/qe/README.md) · [Complete comparison table](results/electrode_prototype/qe/comparisons.csv) · [Relaxed Ti₄NbN₅ cell](results/electrode_prototype/qe/Ti4NbN5.relaxed.vasp)

## What the project achieved and what remains

The project demonstrates a reproducible sequence from grouped measurements to ranking, composition proposal, an evidence-linked temperature estimate, and a physical test that changes how a proposal should be prioritized. The 20% model passed the temperature screen and then faced a competing bulk phase assemblage with lower calculated energy. The 10% and 15% proposals still await comparable DFT studies.

A computational screening paper would benefit from application-specific baselines, broader held-out chemistry tests, convergence checks and a second chemical family. Claiming application novelty requires a literature review. Establishing improved electrode performance requires measurements such as low-power microwave loss on films alongside reference electrodes under comparable conditions.

## Reproduce the archived analysis

From the repository root, install the dependencies in [requirements.txt](requirements.txt) to run the screening workflows. The archived input is already in the repository. The calculation parser and its tests use the Python standard library.

```bash
python run_electrode_screening.py --prototype --phase-data data/materials_project_ti_nb_n_screenshot.json
python run_electrode_screening.py
python compare_prototype_qe.py
python -m unittest test_prototype_qe
```

To rerun the original supervised pipeline or the electronic structure calculations, see the setup instructions and inputs. The commands above can reproduce the DFT comparisons from the archived logs without a Quantum ESPRESSO installation. [Project setup](README.md#5-setup--installation) · [Quantum ESPRESSO reproduction instructions](results/electrode_prototype/qe/README.md#reproduction)
