# MaterialFinal

The agreed research target is discovering superconducting transmon films with **lower measured low-power microwave loss** than matched Nb/Ta/TiN controls. The repository does not yet contain resonator-loss/\(Q_i\) labels, so it cannot train that predictor or claim a low-loss material. Current scripts provide supporting \(T_c\) generalization benchmarks, unvalidated composition hypotheses, and preliminary DFT—not experimental validation.

The generated Nb–Ta and Ti–Nb–N compositions are \(T_c\)-screening hypotheses, not selected low-loss candidates. A preliminary literature rescreen proposes Ti-rich NbTiN (\(x\approx0.10\)–0.15) as a pilot family to investigate, not as a predicted winner; TiN, Nb, and Ta remain matched controls. The Ti–Nb–N stability evidence is inconclusive, and film loss has not been measured. See the [research protocol](RESEARCH_PROTOCOL.md) for the agreed target, literature-informed model workflow, provisional candidate rationale, required data, and validation plan; the [research report](PROJECT_REPORT.md) documents current results and limitations.

## Setup

Use Python 3.10 or later. Run the following from the repository root.

```bash
python -m pip install -r requirements.txt
```

The original pipeline uses the archived [ranking CSV](results/rankings/full_ranking.csv). It is retained for reproducibility only; its heuristic “qubit suitability” score is not a measured or validated device-performance target.

The official UCI archive files are present locally in `data/`, but are excluded by `.gitignore` because of their size. For a fresh checkout, download the [UCI dataset ZIP](https://archive.ics.uci.edu/static/public/464/superconductivty+data.zip) and extract `train.csv` and `unique_m.csv` into `data/`. The family-held-out evaluation verifies that the feature/target rows align with the formula rows before fitting.

## Run the screening and verify the DFT analysis

```bash
python run_electrode_screening.py --prototype --phase-data data/materials_project_ti_nb_n_screenshot.json
python run_electrode_screening.py
python compare_prototype_qe.py
python -m unittest test_prototype_qe
```

The last two commands use the archived logs and require no Quantum ESPRESSO installation. For fresh calculations, see the [Quantum ESPRESSO inputs and methods](results/electrode_prototype/qe/README.md). The earlier fixed-cell calculation is documented with its [CP2K inputs and result](results/electrode_prototype/dft_compact/).

## Original supervised pipeline

```bash
python run_pipeline.py
python run_pipeline.py --no-nn
python run_plots.py
```

The first command runs the full training pipeline. Use the second for a run without the neural network. The third regenerates figures from saved results. The [model section of the research report](PROJECT_REPORT.md#model-and-how-it-works) explains the supervised baseline and the separate composition predictor used for new candidates.

## Supporting \(T_c\) benchmark and hypotheses

Run the fixed-model comparison across random-row, exact-composition-held-out, and elemental-system-held-out folds, export the unranked supported hypotheses with Nb/Ta/TiN reference data, and regenerate figures:

```bash
python evaluate_family_generalization.py
python prepare_candidate_hypotheses.py
python generate_screening_figures.py
python -m unittest test_family_generalization test_candidate_hypotheses test_prototype_qe
```

Outputs are saved under [results/family_holdout](results/family_holdout/). All model comparisons use the same raw 81 descriptors and predeclared settings without hyperparameter tuning. Candidate rows are hypotheses, not a rank order; the stored empirical error ranges are not calibrated per-candidate intervals. The older `results/plots/` figures show the legacy heuristic workflow and are not evidence of electrode performance.

## Results

| File | Contents |
|---|---|
| [Known compositions](results/electrode_screening/known_compositions.csv) | Grouped source measurements; legacy rank fields are not research endpoints |
| [Full proposal list](results/electrode_screening/proposed_compositions.csv) | Generated formulas, support, temperature estimates, and evidence caveats |
| [Prototype shortlist](results/electrode_prototype/proposed_compositions.csv) | The three Ti–Nb–N proposals |
| [Screening validation](results/electrode_screening/validation.json) | Held-out error, baseline, and coverage |
| [Split-protocol benchmark](results/family_holdout/summary.json) | Matched fixed-model results across three split protocols |
| [Unranked candidate hypotheses](results/family_holdout/candidate_hypotheses.csv) | Four supported estimates and measured Nb/Ta/TiN dataset references |
| [Current figures](results/family_holdout/figures/) | Benchmark and hypothesis visualization |
| [Research protocol](RESEARCH_PROTOCOL.md) | Question, endpoints, validation design, and claim boundaries |
| [Literature review and paper roadmap](LITERATURE_REVIEW.md) | Curated references, search scope, and manuscript plan |
| [DFT energy comparisons](results/electrode_prototype/qe/comparisons.csv) | Energies relative to selected competing phases |

## Dataset citation

Kam Hamidieh, “A data-driven statistical model for predicting the critical temperature of a superconductor,” *Computational Materials Science* 154 (2018), 346–354. [Dataset and citation details](https://archive.ics.uci.edu/dataset/464/superconductivty+data)
