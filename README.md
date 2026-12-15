# Engineering Quantum Coherence: ML-Powered Materials Screening for Transmon Qubit Architecture

> **ML-powered materials discovery for enhanced quantum coherence in transmon qubits.**
> This pipeline screens **21,197** superconducting materials and identifies candidates that could reduce decoherence and improve qubit lifetimes — validated against real-world qubit materials like Ta, Al, and Nb.


[Read the research report](PROJECT_REPORT.md) for the composition-level screening workflow, model validation, candidate proposals and DFT findings.

---

## Key Results at a Glance

| Metric | Value |
|---|---|
| Materials screened | **21,197** (15,494 unique formulas) |
| Best test R² | **0.9080** |
| Best test MAE | **6.11 K** |
| High-confidence candidates (score > 0.55) | **134** |
| Known qubit materials in top 2% | **4 / 6** |
| Tantalum (Ta) rank | **#36 / 21,197** (99.8th percentile) |
| Leakage risk | **LOW** (gap = 2.05%) |

---

## Table of Contents

1. [The Physics: Why This Matters](#1-the-physics-why-this-matters)
2. [The Engineering Problem](#2-the-engineering-problem)
3. [Pipeline Architecture](#3-pipeline-architecture)
4. [Key Findings](#4-key-findings)
5. [Setup & Installation](#5-setup--installation)
6. [Running the Pipeline](#6-running-the-pipeline)
7. [Understanding the Results](#7-understanding-the-results)
8. [Project Structure](#8-project-structure)
9. [Limitations & Future Work](#9-limitations--future-work)
10. [Citation](#10-citation)

---

## 1. The Physics: Why This Matters

### What is a Transmon Qubit?
A **transmon** (transmission-line shunted plasma oscillation qubit) is an artificial atom — a superconducting circuit that behaves quantum-mechanically at the macroscopic scale. It is the dominant qubit technology used by IBM, Google, Rigetti, and most major quantum computing programs.

A transmon consists of:
- **Josephson Junction** — A nanometer-thin insulating barrier (AlOₓ) between two superconducting electrodes. Electrons tunnel quantum-mechanically, creating atom-like energy levels.
- **Shunting Capacitor Pads** — Large metal capacitors that reduce sensitivity to charge noise (the key transmon innovation).
- **Microwave Resonator** — Reads the qubit state without destroying it.

Operating at **~15 millikelvin** (0.015 K), the transmon must be cooled ~200× below outer space temperature (2.7 K) using a dilution refrigerator.

### Decoherence — The Core Challenge
**Decoherence** is the process by which a qubit loses its quantum state. The time a qubit holds its state is **T₁ (energy relaxation time)**. In 2025, Tantalum-based qubits achieved **1 ms T₁** — our pipeline independently ranks Ta in the **top 0.2%** of all screened materials.

---

## 2. The Engineering Problem

### The Four Decoherence Loss Channels

| Interface | Loss Contribution | Physical Cause |
|---|:---:|---|
| **SM** (Substrate–Metal) | **45%** | Native oxide (AlOₓ) at the film-substrate boundary hosts TLS defects |
| **JTB** (Josephson Tunnel Barrier) | **30%** | The amorphous AlOₓ junction inherently hosts TLS defects |
| **SA** (Substrate–Air) | **15%** | Adsorbed molecules (water, hydrocarbons) create surface defects |
| **MA** (Metal–Air) | **10%** | Surface oxidation adds lossy amorphous oxide layers |

**Two-Level Systems (TLS)** are atomic-scale defects in disordered oxide layers. Each absorbs energy from the qubit at ~5 GHz. More TLS = faster decoherence.

### The Research Question
> **Can we use machine learning to identify superconducting materials that minimize TLS defects across all four loss channels, thereby increasing qubit coherence time?**

---

## 3. Pipeline Architecture

### v3.1 — Fixed Stacking Architecture

```
Step 1: DATA LOADING
    ↓  Load 21,197 superconductors (UCI dataset + chemical formulas)
    ↓  Clean (remove NaN, duplicates), stratified split (70/15/15)

Step 2: FEATURE ENGINEERING
    ↓  81 original features + 23 physics-informed proxies = 104 total
    ↓  Normalize using RobustScaler (fit on train only)

Step 3: STACKING ENSEMBLE (the B1 fix)
    ↓  Stage 1: K-Fold OOF generation
    ↓    → Random Forest   → 1 scalar prediction per sample
    ↓    → Neural Network   → 32-dim embedding per sample
    ↓  Stage 2: Meta-learner on 33-feature meta-matrix ONLY
    ↓    → XGBoost Judge + RidgeCV Judge
    ↓  ⚠️ Meta-matrix uses ONLY Stage 1 outputs (not raw features)

Step 4: TEST EVALUATION
    ↓  Evaluate RF alone, XGBoost Judge, Ridge Judge on held-out test set
    ↓  Run leakage diagnostic

Step 5: EXPLAINABILITY
    ↓  SHAP analysis on Random Forest (tree-based)
    ↓  Map feature importance → loss channels

Step 6: MATERIAL RANKING + VALIDATION
    ↓  Compute Qubit Suitability Score for all materials
    ↓  Rank all 21,197 materials with chemical formulas
    ↓  Validate against known qubit materials (Ta, Al, Nb, TiN, Nb₃Sn, V₃Si)

Step 7: VISUALIZATION
    →  Publication-quality plots (score distribution, Tc scatter, top candidates)
```

### The Stacking Paradox Fix

The previous architecture had a critical flaw: the meta-learner (XGBoost) saw **all 149 original features + Stage 1 outputs = 182 features**. This allowed the judge to memorize raw features and ignore the base models entirely, defeating the purpose of stacking.

**The fix**: The meta-matrix now contains **only 33 features** — 1 RF prediction + 32 NN embedding dimensions. The judge is forced to learn *how to blend* the base models rather than bypassing them.

| Architecture | Meta-matrix | Leakage Risk |
|---|---|---|
| ❌ Old (broken) | 182 features (raw + Stage 1) | HIGH |
| ✅ New (fixed) | **33 features** (Stage 1 only) | **LOW** (gap = 2.05%) |

### Physics-Informed Features

| Feature | What It Estimates | Loss Channel |
|---|---|---|
| Oxide Formation Tendency | Amorphous oxide growth risk | SM / MA |
| Crystallinity Score | Atomic ordering (fewer TLS) | JTB |
| Dielectric Loss Proxy | TLS coupling strength | TLS |
| Surface Stability Score | Contamination resistance | SA / MA |
| Cryogenic Compatibility | Stability at 15 mK | Cryo |
| Coherence Potential | Weighted composite of above | All |

### The Qubit Suitability Score

```
Score = 0.20 × Tc_normalized           (Can it superconduct?)
      + 0.30 × (1 - oxide_tendency)    (SM/MA: Low oxide formation?)
      + 0.20 × crystallinity           (JTB: Is it crystalline?)
      + 0.10 × surface_stability       (SA: Clean surfaces?)
      + 0.10 × (1 - dielectric_loss)   (TLS: Low coupling?)
      + 0.10 × cryo_compatibility      (Can it operate at 15 mK?)
```

---

## 4. Key Findings

### 4a. Model Performance

#### Stage 1 — Base Models (Out-of-Fold)

| Model | OOF R² |
|---|---|
| **Random Forest** | **0.9163** |
| Neural Network | 0.9017 |

#### Test Set (Held-Out, Never Seen During Training)

| Model | Test R² | MAE | RMSE |
|---|---|---|---|
| **RF Alone** | **0.9080** | **6.11 K** | **10.35 K** |
| Ridge Judge (stacking) | 0.9053 | 6.89 K | 10.51 K |
| XGBoost Judge (stacking) | 0.8785 | 8.64 K | 11.90 K |

> RF alone slightly outperforms stacking on test data. This is a well-documented phenomenon in tabular ML — Random Forests are already extremely strong on structured data with ~100 features.

### 4b. Scoring Architecture

| Sub-score | Correlation with Final Score | Notes |
|---|---|---|
| `cryo_score` | **+0.608** | Dominant driver |
| `jtb_score` | **+0.526** | Josephson tunneling behavior |
| `sm_ma_score` | **+0.523** | Oxide resistance |
| `tc_score` | +0.368 | Tc relevance |
| `tls_score` | +0.268 | TLS coupling |
| `sa_score` | −0.023 | ⚠️ Decorrelated — see Limitations |

### 4c. Top Candidates (Unique Formulas)

| Rank | Formula | Score | Predicted Tc | Actual Tc |
|---|---|---|---|---|
| 1 | **Hg** | 0.639 | 9.1 K | 4.2 K |
| 6 | **Re** | 0.632 | 7.2 K | 1.7 K |
| 10 | **Be** | 0.615 | 8.5 K | 0.6 K |
| 13 | **Cd** | 0.612 | 6.4 K | 0.6 K |
| 21 | **Zn** | 0.608 | 5.1 K | 0.8 K |
| 24 | **Pb** | 0.606 | 12.4 K | 7.2 K |
| 36 | **Ta** | 0.590 | 8.1 K | 4.2 K |
| 43 | **Ir** | 0.589 | 8.9 K | 0.1 K |

All top candidates are known elemental superconductors — **the pipeline is recovering real physics**.

### 4d. Validation Against Known Qubit Materials ✓

| Material | Role | Rank | Percentile | Validated? |
|---|---|---|---|---|
| **Ta** | Emerging standard (1ms T₁) | #36 | 99.8% | ✅ |
| **Al** | Universal junction barrier | #125 | 99.4% | ✅ |
| **Nb** | IBM/Google standard resonator | #305 | 98.6% | ✅ |
| **Pb** | Classic elemental SC | #24 | 99.9% | ✅ |
| TiN | NIST/Google resonator coating | #4,273 | 79.8% | ~ |
| V₃Si | A15 candidate | #11,283 | 46.8% | ✗ |

**4 out of 6 known qubit materials rank in the top 2% — without the model ever being told they are qubit materials.**

### 4e. Ablation Study

| Experiment | Test R² | MAE | Key Insight |
|---|---|---|---|
| RF alone | 0.9080 | 6.11 K | Baseline |
| XGBoost alone | 0.9047 | 6.06 K | Competitive |
| NN alone | 0.8875 | 6.89 K | Weakest on tabular data |
| Stacking (Ridge, 33 features) | **0.9097** | 6.36 K | ★ Beats RF when used correctly |
| Stacking (XGBoost, 33 features) | 0.8943 | 7.84 K | XGBoost judge overfits |
| RF without physics features | 0.9151 | 5.72 K | Better for pure Tc prediction |

**Critical insight**: Physics features *slightly hurt* raw Tc prediction (−0.007 R²) but **completely change the material ranking** (0/10 overlap in top candidates). Without physics features, the model just selects highest-Tc materials — which are often terrible qubits.

---

## 5. Setup & Installation

### Prerequisites
- **Python 3.8+** (3.10+ recommended)
- **pip** (Python package manager)

### Install

```bash
# Clone
git clone https://github.com/DeCleamo/MaterialFinal.git
cd MaterialFinal

# Install dependencies
pip install -r requirements.txt
```

### Required Data Files
Place these in `data/`:
- `train.csv` — UCI Superconductivity Dataset (21,263 rows × 82 columns)
- `unique_m.csv` — Chemical formulas aligned row-by-row with train.csv

Download from [UCI ML Repository (ID: 464)](https://archive.ics.uci.edu/dataset/464/superconductivty+data).

---

## 6. Running the Pipeline

### Transmon electrode screening and composition proposals

```bash
python run_electrode_screening.py --prototype
python run_electrode_screening.py
```

Both runs read reported critical temperatures from
`results/rankings/full_ranking.csv`. The prototype writes three Ti–Nb–N
proposals to `results/electrode_prototype/`. The full run writes the ranking
of known compositions and considers substitutions in selected nitride and
alloy families in `results/electrode_screening/`. Each run saves the
cross-validation results and an unrelaxed POSCAR for each proposal. The
POSCAR contains one arrangement of the substituted atoms. Phase stability
and the physical structure of a film require further evidence.

Use `--input` for another ranking CSV with `formula` and `actual_Tc_K`
columns. With `--phase-data`, the pipeline can annotate both rankings with
exact formula-ratio matches from a local Materials Project summary export.
Supply a JSON array of records or an object with a `data` array. Each
record needs a `material_id` and a `composition_reduced` or `composition`
element-count mapping. The optional `energy_above_hull` is in eV per atom
for the database phase. Matching a formula does not establish that the
generated POSCAR has that phase or energy.

The default screening margin requires a critical temperature of at least
0.15 K, ten times the assumed operating temperature of 15 mK. Both values can
be adjusted through `--operating-temperature` and `--margin-factor`. The ranking
uses temperature margin status and then compositional similarity to Al, Nb, Ta,
TiN, or NbN. The similarity is a proxy for chemical proximity. Microwave loss
and phase stability require independent evidence.

### CP2K calculations for the Ti–Nb–N prototype

```bash
python prepare_prototype_dft.py
python prepare_prototype_dft.py --compact --kpoints 2 2 2
```

The inputs in `results/electrode_prototype/dft/` use PBE with matching CP2K
basis sets and potentials from `BASIS_MOLOPT_UZH` and `POTENTIAL_UZH`.
Point `CP2K_DATA_DIR` at the directory containing those files and run
`cp2k -i Ti0.9Nb0.1N.inp -o Ti0.9Nb0.1N.out` from a calculation directory
containing the input. The generated inputs are fixed-geometry calculations.
Pass `--relax --output <directory>` to generate cell-relaxation inputs
separately. The TiN and NbN inputs use the same starting cell as the mixed
compositions to define a constrained rocksalt reference. Full phase-stability
calculations require converged settings, relaxed structures, and additional
competing phases evaluated on a compatible energy scale.

The second command writes the smallest exact rocksalt cell for the 20% Nb
proposal, Ti₄NbN₅, alongside 10-atom TiN and NbN references in
`results/electrode_prototype/dft_compact/`. These three fixed-cell energies
can be compared against separation into the two constrained rocksalt
endpoints. For a full hull calculation, also evaluate other competing phases.

### Relaxed Ti₄NbN₅ and competing phases

The [Quantum ESPRESSO study](results/electrode_prototype/qe/README.md)
tests one ordered 10-atom structure at 20% Nb on the metal sites. It
compares the energy with mixtures of TiN and two forms of NbN, and with
TiN plus the trigonal TiNbN₂ phase from the Materials Project search.
All energies in each comparison use a common method.

```bash
python compare_prototype_qe.py
python -m unittest test_prototype_qe
```

These commands read the saved logs without running DFT. The screening
script links the final comparisons to proposals with the same
elemental ratios in `separate_ordering_dft`. This evidence describes a
different arrangement from the 40-atom POSCAR. It leaves the composition
ranking and predicted critical temperatures unchanged.

### Original ML pipeline

```bash
# Full pipeline (with Neural Network) — ~9 minutes
python run_pipeline.py

# Quick mode (skip NN, RF-only stacking) — ~30 seconds
python run_pipeline.py --no-nn

# Custom settings
python run_pipeline.py --n-folds 5 --nn-epochs 300 --output results
```

| Command | What It Does | Time |
|---|---|---|
| `python run_pipeline.py` | Full pipeline (RF + NN → XGB/Ridge judges) | ~9 min |
| `python run_pipeline.py --no-nn` | RF-only stacking (skip NN) | ~30 sec |
| `python run_plots.py` | Regenerate publication-quality plots | ~5 sec |

### Expected Output

```
╔════════════════════════════════════════════════════════════════════╗
║  TRANSMON QUBIT MATERIALS SCREENING — ML PIPELINE               ║
║  Engineering Quantum Coherence via Data-Driven Material Design   ║
╚════════════════════════════════════════════════════════════════════╝

▶ Step 1/7: Loading and preparing dataset...
▶ Step 2/7: Engineering physics-informed features...
▶ Step 3/7: Training stacking ensemble...
    Meta-matrix shape: (14837, 33)  ← THIS is the fix
▶ Step 4/7: Evaluating on test set...
    🏆 Best: RF_Alone (R² = 0.9080)
▶ Step 5/7: Running leakage diagnostic...
    Risk: LOW
▶ Step 6/7: Explainability analysis...
▶ Step 7/7: Ranking materials...
    ✓ VALIDATED: 4/6 known qubit materials rank in top 10%

╔════════════════════════════════════════════════════════════════════╗
║  PIPELINE COMPLETE                                              ║
║  Total time: 542.5s                                              ║
║  Materials screened: 21197                                       ║
╚════════════════════════════════════════════════════════════════════╝
```

---

## 7. Understanding the Results

### Output Files

```
results/
├── plots/
│   ├── score_distribution.png      ← Histogram of Qubit Suitability Scores
│   ├── tc_scatter.png              ← Predicted vs Actual Tc scatter plot
│   └── top_candidates_bar.png      ← Top 15 unique candidates bar chart
├── rankings/
│   ├── top50_candidates.csv        ← Top 50 materials with formulas + all scores
│   ├── full_ranking.csv            ← All 21,197 materials ranked
│   └── ranking_stats.json          ← Summary statistics
├── models/
│   ├── rf_final.pkl                ← Trained Random Forest
│   ├── nn_final.pt                 ← Trained Neural Network (PyTorch)
│   ├── xgb_judge.pkl               ← XGBoost meta-learner
│   ├── ridge_judge.pkl             ← Ridge meta-learner
│   └── pipeline_metrics.json       ← Stage 1 + Stage 2 metrics
├── training_summary.json           ← Full pipeline summary
├── test_evaluation.json            ← Test set metrics for all models
└── leakage_diagnostic.json         ← Stacking leakage check
```

### How to Read the Ranking CSV

| Column | Meaning |
|---|---|
| `rank` | Overall rank (1 = best candidate) |
| `formula` | Chemical formula (e.g., Ta1, Nb1, Hg1) |
| `qubit_suitability_score` | Composite score (0–1, higher = better) |
| `predicted_Tc_K` | ML-predicted critical temperature (Kelvin) |
| `actual_Tc_K` | Measured critical temperature |
| `sm_ma_score` | Oxide resistance (SM/MA channels) |
| `jtb_score` | Crystallinity (JTB channel) |
| `sa_score` | Surface stability (SA channel) |
| `tls_score` | TLS defect coupling |
| `cryo_score` | Cryogenic compatibility |

### Score Thresholds

| Threshold | N Materials | % of Dataset | Interpretation |
|---|---|---|---|
| ≥ 0.55 | 134 | 0.6% | High-confidence candidates |
| ≥ 0.50 | 444 | 2.1% | Strong candidates |
| ≥ 0.45 | 1,921 | 9.1% | Moderate candidates |
| ≥ 0.40 | 7,133 | 33.7% | Above average |

---

## 8. Project Structure

```
re/
├── src/
│   ├── __init__.py
│   ├── data_loader.py              # Load UCI data + formulas, clean, split
│   ├── feature_engineering.py      # 23 physics-informed proxy features
│   ├── models.py                   # RF, XGBoost, Neural Network definitions
│   ├── stacking.py                 # ★ Fixed stacking pipeline (33-feature meta-matrix)
│   ├── ablation.py                 # 7-experiment ablation study
│   ├── evaluate.py                 # Test evaluation
│   ├── explainability.py           # SHAP analysis
│   ├── rank_materials.py           # Qubit scoring + known material validation
│   └── visualize.py                # Publication-quality figures
├── data/                           # train.csv + unique_m.csv (not in repo)
├── results/                        # Auto-generated output
├── dashboard/                      # Interactive web dashboard
├── run_pipeline.py                 # ← MAIN ENTRY POINT
├── run_plots.py                    # Regenerate plots from saved rankings
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 9. Limitations & Future Work

### Known Limitations

1. **`sa_score` is decorrelated** (r = −0.023 with final score) — surface anisotropy contributes almost nothing to the current ranking. Needs re-weighting or replacement with a surface participation ratio proxy.

2. **Tc overshoot for low-Tc materials** — Materials with actual Tc < 1 K get predicted Tc of 5–8 K on average. This inflates their qubit score. Median absolute error is 5.19 K; for the qubit-relevant 5–10 K range, MAE drops to 4.67 K.

3. **Formula duplication** — Y₁Ba₂Cu₃O₇ appears 110 times (different crystal structures). Top rankings should be interpreted on deduplicated formulas.

4. **Stacking marginal on tabular data** — RF alone (R² = 0.9080) matches or beats the stacking ensemble on this dataset. The architecture is correct but the practical benefit is small for this feature set.

### Future Directions

- **GNN/Transformer embeddings**: Replace the simple NN with crystal graph neural networks (CGCNN, MEGNet) for richer structural representations in Stage 1.
- **Active learning**: Use the top candidates to guide DFT calculations and iteratively refine the model.
- **Multi-objective optimization**: Jointly optimize Tc, TLS density, and fabrication feasibility.
- **Experimental validation**: Fabricate thin films of top novel candidates (Ir, Os, W, Cd-Hg alloys) and measure actual coherence times.

---

## 10. Citation

```bibtex
@article{hamidieh2018data,
  title={A data-driven statistical model for predicting the critical 
         temperature of a superconductor},
  author={Hamidieh, Kam},
  journal={Computational Materials Science},
  volume={154},
  pages={346--354},
  year={2018},
  publisher={Elsevier}
}
```

**Dataset**: UCI Machine Learning Repository, ID: 464  
**URL**: https://archive.ics.uci.edu/dataset/464/superconductivty+data

---

*Research use only. Built for quantum coherence engineering research.*
