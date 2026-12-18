# Research target and evaluation protocol

## Agreed research target

**Primary outcome: lower microwave loss in superconducting transmon electrodes.** Candidate \(T_c\) and phase stability are eligibility constraints, not proxies for device performance. The repository currently has no measured resonator-loss or qubit-coherence labels, so it cannot yet train or validate a loss predictor. The existing \(T_c\) benchmark is supporting groundwork only; no model architecture change can substitute for the missing target data.

The paper's discovery claim must be tied to a small candidate set, matched Nb/Ta/TiN control films, and measured device-relevant outcomes. Until those experiments exist, compositions remain hypotheses and the work must be described as computational screening/protocol development—not validated transmon-material discovery.

## Research question

> Can a composition- and process-aware, uncertainty-calibrated model identify a reproducible superconducting film composition with lower single-photon resonator loss than matched Nb, Ta, and TiN controls?

### Primary endpoint

- Primary response: internal resonator loss \(1/Q_i\), analyzed on a logarithmic scale, at a pre-specified low-power/single-photon condition.
- Record resonator frequency, temperature, photon occupancy, geometry, substrate, fabrication batch, deposition/annealing, film thickness, composition, phase/texture, roughness, and surface treatment alongside each measurement.
- Compare candidates and controls fabricated and measured under matched conditions. Treat wafer, fabrication batch, and source study as grouping variables; repeated devices are not independent material samples.
- Secondary eligibility outcomes: superconducting transition temperature and width, composition, phase/texture, and film reproducibility. Qubit \(T_1\) is a later endpoint and is not inferred from \(Q_i\) alone.

The existing UCI `critical_temp` target may help screen for superconductivity, but it does not measure resonator loss.

## Supporting \(T_c\) benchmark data and leakage controls

This benchmark is an auxiliary superconductivity screen, not the primary transmon-loss model:

- Source: UCI Superconductivity dataset (ID 464), 21,263 rows, 81 supplied descriptors, formula and target companion file.
- Verify target values and row counts match between the descriptor and formula files before training.
- Normalize each formula to exact elemental fractions for composition grouping; formula string order must not create different groups.
- Group by the sorted element set for the hardest split. No element-system group may appear in both train and test for a fold.
- Each preprocessing step that learns parameters must be fit within the training fold. Ridge scaling is implemented inside its training-fold pipeline.
- Do not tune hyperparameters on these reported folds. The current model set is a fixed baseline comparison; any later tuning requires nested grouped validation.

## Fixed model comparisons

All models use the same raw 81 UCI descriptors and fold assignments:

1. Median-only `DummyRegressor`.
2. `StandardScaler` + `Ridge(alpha=1.0)`.
3. Random Forest using the existing project settings (500 trees, max depth 20, minimum split 5, minimum leaf 3, square-root feature sampling).
4. `HistGradientBoostingRegressor` with fixed settings recorded by the evaluation script.

This is not a new model architecture or a claim that one model is optimal. It is a pre-specified comparison under multiple split protocols. If different model features or tuning are introduced, they must be compared on identical outer folds and the model-selection process must be isolated from final evaluation.

## Literature-informed model and discovery workflow

The architecture should be selected to answer the loss question, rather than to maximize model complexity:

1. **Curate device-level evidence.** Assemble loss measurements with fabrication, structure, surface, substrate, resonator, and measurement-condition metadata. Preserve paper, wafer, and device identifiers; do not average away meaningful process variation or treat devices from one wafer as independent materials.
2. **Establish honest baselines.** Compare simple process-only and composition-only regressors against a joint model. Include a hierarchical or grouped Gaussian-process baseline where data volume permits, and report calibrated predictive uncertainty. The recent GP-\(T_c\) work motivates probabilistic composition learning, but its \(T_c\) success does not establish that electron-affinity features predict microwave loss.
3. **Represent composition and process separately.** Test element-fraction/element-embedding representations and physically motivated composition descriptors alongside explicit process/surface/device features. Use ablations to establish whether chemistry adds predictive value beyond fabrication and measurement context.
4. **Validate transfer before screening.** Hold out entire papers, wafers/batches, and, when sample counts support it, material families. Calibrate intervals only on independent grouped calibration data. A random device split is not sufficient.
5. **Select candidates with constrained active learning.** Optimize predicted low-power loss, subject to superconducting \(T_c\), phase/stability, and synthesis constraints; include uncertainty and chemical novelty in selection. Do not rank candidates by \(T_c\) alone.
6. **Use computation for triage, experiments for the claim.** DFT can compare plausible structures and competing phases, but cannot establish low microwave loss. Fabricate and measure candidates beside matched controls, then feed the measured results into the next selection cycle.

The experimental target, candidate family, and controls must be fixed before model fitting. No candidate loss estimates should be generated until a traceable measured-loss dataset exists.

## Candidate hypotheses and current evidence

The current substitution templates produce Nb–Ta body-centered-cubic alloy and Ti–Nb–N rocksalt nitride formulas. Keep only proposals with at least three measured compositions from the same elemental system within total-variation distance 0.08. This support rule yields a small table without assigning candidates a winner score.

These are \(T_c\)-screening hypotheses only; none has a measured resonator-loss estimate. Compare candidate \(T_c\) estimates to normalized-formula aggregates for Nb, Ta, and TiN in the same UCI-derived table, while clearly distinguishing these from matched film measurements. Each candidate record must retain neighbors, support, structure status, DFT caveats, and lack of experimental validation. Absence from the UCI file does not establish novelty.

Current reference medians are Nb **9.19 K** (16 records), Ta **4.41 K** (10 records), and TiN **5.49 K** (3 records). The proposed values are model estimates, not observations. The stored error ranges are not calibrated candidate-level prediction intervals. The Ti–Nb–N 20% ordering has limited DFT evidence against some tested mixtures and must not be described as stable or preferred.

The current Ti–Nb–N evidence is not decisive: archived Quantum ESPRESSO comparisons vary with sampling and competing phases, while a separate fixed-geometry CP2K endpoint comparison uses a different setup. Neither is a converged phase-stability assessment. Resolve structure enumeration, relaxation, numerical convergence, and the relevant competing-phase hull before committing this family as the lead candidate.

### Preliminary literature-based rescreen (not a novelty clearance)

- **Provisional pilot family: Ti-rich NbTiN**, written \( \mathrm{Ti}_{1-x}\mathrm{Nb}_x\mathrm{N} \). A small initial composition ladder could test \(x=0.10\) and \(0.15\), with TiN as the \(x=0\) control. Keep \(x=0.20\) as an exploratory point only after its competing-phase/ordering uncertainty is resolved. These are experimental design points, not model-selected winners.
- **Why this is testable:** reactive sputtering/co-sputtering studies demonstrate control of Ti–Nb–N composition and process, while published NbTiN resonator work already measures single-photon \(Q_i\). A controlled low-loss map over the Ti-rich composition/process region could therefore extend beyond predicting \(T_c\), provided a full novelty review confirms the gap.
- **Why this is not yet a new-material claim:** NbTiN is an established superconducting film family, and epitaxial TiN already has strong single-photon resonator results. The novelty would need to be a reproducible, controlled improvement in measured loss or a defensible active-learning process—not merely a previously unlisted formula.
- **Controls:** fabricate TiN, Nb, and Ta controls under the same substrate, resonator geometry, processing and measurement protocol. A known NbTiN resonator recipe may serve as an additional process benchmark where feasible.
- **Deprioritized as the lead candidate:** Nb–Ta alloy has local \(T_c\) support, but no evidence here that the alloy reduces microwave loss. Recent Ta-capped Nb work already reports high near-single-photon \(Q_i\); use it as literature/process context, not as a novel candidate claim.

Before finalizing this pilot set, confirm candidate composition range and synthesis conditions with the lab, search prior low-power resonator measurements for Ti-rich NbTiN specifically, and converge the structural/phase analysis. The current evidence supports testing the question, not predicting the answer.

## Experimental validation required for a discovery claim

Experimental synthesis access may be arranged later; no measurements are currently available. A transmon-material discovery paper requires candidate and control films processed comparably, with at least:

- measured superconducting transition temperature and transition width;
- film composition and phase/texture characterization;
- thickness, roughness, substrate, and deposition/annealing provenance;
- low-power/single-photon resonator internal quality factor or equivalent microwave-loss measurement under pre-specified temperature, frequency, and photon occupancy;
- repeated devices and fabrication batches sufficient to separate material effects from device/process variation;
- qubit \(T_1\)/coherence only if suitable devices are fabricated.

Nb, Ta, and TiN should be controls measured with comparable substrates, geometry, and process. A higher \(T_c\) alone is not evidence of lower loss or better qubit coherence.

## Current status and claim boundaries

### Supported by the current branch

- A fixed-model \(T_c\) comparison across row-, exact-composition-, and elemental-system-held-out splits.
- A small, transparent set of unvalidated composition hypotheses and UCI-derived \(T_c\) reference summaries.
- Preliminary, incomplete Ti–Nb–N calculations that do not establish phase stability.

### Not yet supported

- Any model prediction of microwave loss, \(Q_i\), or qubit coherence.
- A validated qubit-suitability ranking or a best electrode claim.
- Novelty of any formula based only on absence from UCI.
- Candidate-specific confidence intervals from the current empirical error ranges.
- Experimental \(T_c\), film stability, microwave loss, resonator \(Q_i\), or qubit coherence for proposed compounds.
- Complete bulk phase stability or a convex-hull claim for the Ti–Nb–N prototype.

## Reproducible commands

```bash
python evaluate_family_generalization.py
python prepare_candidate_hypotheses.py
python generate_screening_figures.py
python -m unittest test_family_generalization test_candidate_hypotheses test_prototype_qe
```

The evaluation summary and out-of-fold predictions are written to `results/family_holdout/`. The manuscript should report fixed settings, group definitions, all folds, and limitations; do not describe the candidate appendix as an experimental discovery.

The first model-training milestone for the agreed target is blocked on obtaining traceable measured-loss data. Until then, do not train a surrogate on \(T_c\) and present it as a loss predictor.
