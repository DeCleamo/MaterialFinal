# MaterialFinal

MaterialFinal ranks superconducting compositions and proposes candidate materials for transmon capacitor electrodes. The screening workflow groups 21,197 reported records into 15,164 distinct compositions. It ranks known materials using reported transition temperatures and estimates temperatures for proposals when nearby measurements provide enough support.

The Ti–Nb–N prototype proposed three compositions. For the 20% Nb candidate, the model estimated a transition temperature of 11.01 K. The DFT study tested one ordered structure and found that TiN plus hexagonal NbN had lower calculated energy at every sampling level tested. Film stability and microwave performance remain unverified. [Research report](PROJECT_REPORT.md)

## Setup

Use Python 3.10 or later. Run the following from the repository root.

```bash
python -m pip install -r requirements.txt
```

The composition screen reads the archived [ranking CSV](results/rankings/full_ranking.csv). To train the original supervised models, use the aligned `train.csv` and `unique_m.csv` files from the [UCI Superconductivity dataset](https://archive.ics.uci.edu/dataset/464/superconductivty+data) in `data/`.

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

## Results

| File | Contents |
|---|---|
| [Known compositions](results/electrode_screening/known_compositions.csv) | Grouped measurements and ranks |
| [Full proposal list](results/electrode_screening/proposed_compositions.csv) | Candidate formulas, available temperature estimates, and evidence |
| [Prototype shortlist](results/electrode_prototype/proposed_compositions.csv) | The three Ti–Nb–N proposals |
| [Screening validation](results/electrode_screening/validation.json) | Held-out error, baseline, and coverage |
| [DFT energy comparisons](results/electrode_prototype/qe/comparisons.csv) | Energies relative to selected competing phases |

## Dataset citation

Kam Hamidieh, “A data-driven statistical model for predicting the critical temperature of a superconductor,” *Computational Materials Science* 154 (2018), 346–354. [Dataset and citation details](https://archive.ics.uci.edu/dataset/464/superconductivty+data)
