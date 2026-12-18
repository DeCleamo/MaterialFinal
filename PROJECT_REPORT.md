# MaterialFinal research report

## Aim and scope

The agreed research target is to discover superconducting transmon films with **lower measured low-power microwave loss** than matched Nb/Ta/TiN controls. The repository does not contain measured resonator-loss/\(Q_i\) labels or candidate-device measurements, so the current branch cannot train or validate a low-loss predictor. Its \(T_c\) generalization benchmark, composition hypotheses, and preliminary DFT are supporting groundwork only—not a transmon-performance result.

The legacy model/ranking and composition proposal workflows are retained as reproducible background. Four proposals that pass a transparent local-neighbor support rule are included only as **unvalidated hypotheses** and compared with measured-dataset summaries for Nb, Ta, and TiN. A limited DFT study examines one Ti–Nb–N ordering. The research question, metrics, split protocols, and claim boundaries are defined in the [research protocol](RESEARCH_PROTOCOL.md).

## Dataset and screening population

The [UCI Superconductivity dataset](https://archive.ics.uci.edu/dataset/464/superconductivty+data) provides elemental descriptors and reported superconducting transition temperatures, with formulas available in the companion file. The archived input contains **21,197 records**. Normalizing formulas to elemental fractions gives **15,164 distinct compositions** for composition-level screening. These counts describe measurements and formula ratios, respectively. The dataset does not resolve a distinct physical sample or crystal phase for every row.

Equivalent ratios and formula reorderings are grouped. The screening table retains the number of observations and minimum, median and maximum reported temperatures per group. Repeated formulas can represent differing samples, phases, processing conditions or reporting. The dataset generally cannot identify the cause of a particular spread. The composition screen uses the grouped collection, with separate eligibility and coverage rules for ranking and estimating a new formula. [Archived input](results/rankings/full_ranking.csv) · [Grouped results](results/electrode_screening/known_compositions.csv)

## Model and how it works

### Original supervised model

The original pipeline loads the UCI descriptors, adds 23 engineered features to the 81 input descriptors, and uses a 70/15/15 temperature-stratified row split. Its base models are a Random Forest and a neural network. Out-of-fold training produces a 33-column input for the stacking models, consisting of one forest prediction and a 32-dimensional neural network embedding. XGBoost and ridge regression are evaluated as the second-stage models. The pipeline also computes SHAP explanations for the forest and a **legacy heuristic score** from temperature and composition-derived proxies. That score is not calibrated to measured transmon loss or coherence and is excluded from the research contribution.

The archived run reports test R² of 0.9080 and MAE of 6.11 K for the standalone forest. Ridge stacking scored 0.9053 and 6.89 K, and XGBoost stacking scored 0.8785 and 8.64 K. These are row-split results. Equivalent formulas can cross that split, so the figures provide limited evidence for prediction on unseen compositions. SHAP describes model behavior, and the suitability proxies have no direct calibration to device loss or coherence. [Original pipeline](run_pipeline.py) · [Archived test evaluation](results/test_evaluation.json)

### Composition-level predictor and decision rule

1. **Generate proposals.** Substitute metals at selected fractions in rocksalt nitride or body-centered cubic alloy templates. Exclude ratios already present in the input and save an idealized starting geometry where applicable.
2. **Find local evidence.** Select the three closest grouped compositions with the same element set. Distance is half the sum of the absolute differences in atomic fractions. All three neighbors must fall within a distance of 0.08.
3. **Estimate or abstain.** Average the three median temperatures with inverse-distance weights. If coverage is insufficient, leave the estimate blank. Use the 90th percentile of absolute held-out errors from an applicable validation group to give an empirical error range around the estimate.
4. **Legacy ranking (not part of the research contribution).** Earlier reports thresholded \(T_c\) and sorted by chemical similarity to Al, Nb, Ta, TiN or NbN. This is not a qubit-performance metric and is not used as evidence or as a candidate winner rule in the benchmark paper.

Five-fold cross-validation holds out exact composition groups. The table compares the predictor with the same-element-system median baseline on the subset where the predictor returned a temperature.

| Held-out group | Estimated / total | Predictor MAE | Baseline MAE |
|---|---:|---:|---:|
| All compositions | 8,973 / 15,164 | 5.61 K | 9.51 K |
| Nitrogen-containing | 84 / 245 | 1.73 K | 2.27 K |
| Reported temperature ≤10 K | 2,125 / 5,740 | 2.32 K | 4.53 K |
| Proposed nitride element systems | 1 / 24 | 3.67 K | 0.92 K |

The low coverage in the proposed nitride systems limits conclusions about those families. The three Ti–Nb–N proposal ranges therefore use the broader nitrogen-containing error scale of 3.29 K. These are empirical ranges without a per-formula coverage guarantee. [Screening implementation](run_electrode_screening.py) · [Validation output](results/electrode_screening/validation.json)

### Held-out elemental-system evaluation

The official UCI `train.csv` and `unique_m.csv` files are now present in `data/`; their 21,263 rows align exactly by reported \(T_c\), and the feature file contains 81 descriptors. We grouped each formula by its exact set of elements and used five-fold `GroupKFold`, keeping every record from an elemental system in one fold. This produced **3,365 held-out elemental systems** across the five folds.

A Random Forest using the project's forest hyperparameters, trained on the raw 81 descriptors, achieved pooled out-of-fold \(R^2=0.849\), MAE \(=8.60\) K and RMSE \(=13.30\) K. A per-fold training-median baseline had MAE \(=27.53\) K. This is encouraging evidence that descriptors carry signal beyond a global mean, but it does not establish reliable prediction for every new family. It is not a direct comparison with the archived 104-feature row-split result: both the features and split protocol differ.

The separate composition interpolator requires neighbors from the same elemental system. Under the same grouped holdout rule it predicted **0 of 15,164 compositions** (0% coverage); its MAE is undefined because it abstained on every case. This is a property of the method's support rule, not evidence that the underlying temperatures are predictable with zero error. [Evaluation code](evaluate_family_generalization.py) · [Summary and out-of-fold predictions](results/family_holdout/) · [System-held-out figure](results/family_holdout/figures/element_system_holdout.png)

### Matched split-protocol benchmark

To make the split comparison controlled, fixed baseline models are evaluated with the same raw 81 descriptors and folds: a median dummy, scaled ridge, the project-configured Random Forest, and fixed HistGradientBoosting. The protocols are (1) shuffled random rows, (2) grouped exact normalized elemental ratios, and (3) grouped exact elemental systems. The evaluation reports pooled \(R^2\), MAE, RMSE, system-macro MAE and per-fold metrics. No hyperparameter search is performed; choosing and tuning a final winner would require nested grouped validation.

| Fixed model | Random-row MAE (K) | Exact-composition MAE (K) | Held-out-system MAE (K) |
|---|---:|---:|---:|
| Median baseline | 27.51 | 27.51 | 27.53 |
| Scaled ridge | 13.35 | 13.42 | 13.86 |
| Random Forest | 5.40 | 5.64 | 8.60 |
| HistGradientBoosting | 6.31 | 6.48 | 8.53 |

On the elemental-system split, Random Forest \(R^2=0.849\), RMSE \(=13.30\) K; HistGradientBoosting \(R^2=0.850\), RMSE \(=13.26\) K. These are fixed baseline settings, not tuned winning results. The comparable system-held-out errors are higher than the random-row errors, illustrating why a row split alone is inadequate for a new-chemistry claim. The protocol results and out-of-fold predictions are saved in [results/family_holdout](results/family_holdout/). This benchmark compares existing model families; it is not a newly invented architecture.

### Figure provenance

The existing [legacy candidate ranking figure](results/plots/top_candidates_bar.png) ranks elements such as Hg, Re and Be using the heuristic `qubit_suitability_score`; it does not depict the current composition proposals. The legacy score-distribution and radar plots have the same scope limitation. The [legacy \(T_c\) scatter](results/plots/tc_scatter.png) includes training, validation and test rows, so it is not a held-out-only parity plot. Keep these files for historical context, but do not use them to support claims about the present screening workflow. The new [split-protocol figure](results/family_holdout/figures/element_system_holdout.png) and [supported proposal estimates](results/family_holdout/figures/supported_candidate_estimates.png) are generated from the current evaluation and proposal CSV. Their error bars are empirical error ranges, not calibrated per-candidate prediction intervals.

## Candidate hypotheses (not discoveries)

The proposal generator created predefined substitutions in Nb-based BCC alloys and rocksalt nitrides. Of 28 formulas absent from the input file, four currently meet the minimum local-neighbor support rule. This is not a novelty determination. The four are exported **without a rank** in [candidate_hypotheses.csv](results/family_holdout/candidate_hypotheses.csv).

The UCI-derived reference medians are Nb **9.19 K** (16 records; range 7.13–9.71 K), Ta **4.41 K** (10; 4.21–4.48 K), and TiN **5.49 K** (3; 4.86–5.60 K). They are grouped database measurements, not matched film measurements. Candidate estimates and stored empirical error ranges cannot establish superiority over these references.

| Candidate hypothesis | Estimated \(T_c\) | Stored empirical error range | Same-system supported compositions | Evidence status |
|---|---:|---:|---:|---|
| Nb₀.₉₅Ta₀.₀₅ | 8.70 K | 8.01–9.40 K | 11 | Unrelaxed BCC substitution; no stability/loss/device data |
| Ti₀.₉Nb₀.₁N | 7.24 K | 3.95–10.54 K | 3 | Unrelaxed rocksalt substitution; no stability/loss/device data |
| Ti₀.₈₅Nb₀.₁₅N | 8.62 K | 5.33–11.91 K | 4 | Unrelaxed rocksalt substitution; no stability/loss/device data |
| Ti₀.₈Nb₀.₂N | 11.01 K | 7.72–14.30 K | 5 | Separate ordering has limited DFT evidence against tested mixtures |

The \(T_c\) ranges are based on subgroup 90th-percentile absolute errors and have no candidate-level coverage guarantee. The 20% nitride should not be read as the top candidate: its estimate is not an experimental result, and the tested ordered cell is higher in energy than the TiN + hexagonal NbN mixture at the reported sampling levels. None of these candidates has a measured film or device property. [Prototype evidence and neighbors](results/electrode_prototype/proposed_compositions.csv) · [Full proposal list](results/electrode_screening/proposed_compositions.csv)

### Preliminary rescreen for the low-loss target

A focused literature rescreen provisionally favors testing **Ti-rich NbTiN**, \( \mathrm{Ti}_{1-x}\mathrm{Nb}_x\mathrm{N} \), around \(x=0.10\)–0.15, with TiN as the composition control and Nb/Ta as electrode controls. Reactive sputtering can vary composition and process, and prior NbTiN resonator studies establish a measurable single-photon \(Q_i\) baseline. The likely contribution is a controlled composition/process-to-loss study, not discovery of the NbTiN family; published TiN/NbTiN resonator work means novelty must be checked carefully. The \(x=0.20\) proposal remains exploratory because its limited DFT comparison is inconclusive. The recently reported Ta-capped Nb result is relevant prior art and a process benchmark, not a new candidate claim. This shortlist is provisional pending lab recipe confirmation and a fuller prior-art search. [Protocol and candidate rationale](RESEARCH_PROTOCOL.md#preliminary-literature-based-rescreen-not-a-novelty-clearance)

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

The current codebase provides a controlled split-protocol \(T_c\) benchmark, four supported composition hypotheses, and preliminary Ti–Nb–N calculations. These are supporting assets only: they do not train a loss model, establish candidate stability, or show that a proposal is a better transmon electrode. The 20% nitride's incomplete and method-dependent DFT evidence is a reason not to select it as the lead candidate yet.

The agreed paper target is measured low-power microwave loss. Its architecture and candidate-selection loop remain a research design, not implemented or trained, because the repository has no traceable \(Q_i\)/loss dataset. The next decisive step is data and experimental protocol development—not adding a more complex \(T_c\) model.

## Research-paper readiness

The current branch is not yet a low-loss discovery paper. The \(T_c\) benchmark is supporting evidence and the formulas remain hypotheses; neither selects nor validates a better electrode. The intended paper-level contribution now requires a traceable device-level loss dataset, paper-/wafer-grouped model evaluation, and matched candidate/control resonator measurements.

Before a low-loss model can be trained or a discovery claim made:

1. Curate measured low-power/single-photon \(Q_i\) or \(1/Q_i\) with composition, structure, substrate, film, fabrication, geometry, frequency, temperature, photon occupancy, paper, and wafer/batch provenance.
2. Compare composition-only, process-only, and joint baselines; evaluate uncertainty under held-out papers and fabrication batches.
3. Use constrained active learning and DFT stability/phase triage to choose a small, synthesis-feasible set. DFT does not predict microwave loss.
4. Fabricate and measure candidates beside Nb/Ta/TiN controls under matched conditions; feed results back into the next selection cycle.
5. Treat \(T_c\) and phase stability as eligibility constraints. Do not claim lower loss or improved qubit coherence from a \(T_c\) score.

The task definition and claim boundaries are in [RESEARCH_PROTOCOL.md](RESEARCH_PROTOCOL.md). The curated literature matrix, search scope, and manuscript outline are in [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md); this is a starting review, not an exhaustive census of every publication.

## Reproduce the archived analysis

From the repository root, install the dependencies in [requirements.txt](requirements.txt) to run the screening workflows. The archived input is already in the repository. The calculation parser and its tests use the Python standard library.

```bash
python run_electrode_screening.py --prototype --phase-data data/materials_project_ti_nb_n_screenshot.json
python run_electrode_screening.py
python compare_prototype_qe.py
python -m unittest test_prototype_qe
```

To rerun the original supervised pipeline or the electronic structure calculations, see the setup instructions and inputs. The commands above can reproduce the DFT comparisons from the archived logs without a Quantum ESPRESSO installation. [Project setup](README.md#setup) · [Quantum ESPRESSO reproduction instructions](results/electrode_prototype/qe/README.md#reproduction)
