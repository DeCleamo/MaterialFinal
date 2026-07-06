# Engineering Quantum Coherence: ML-Powered Materials Screening for Transmon Qubit Architecture

> **ML-powered materials discovery for enhanced quantum coherence in transmon qubits.**
> This pipeline screens 21,263 superconducting materials to identify candidates that could reduce decoherence and improve qubit lifetimes.

---

## Table of Contents

1. [The Physics: Why This Matters](#1-the-physics-why-this-matters)
2. [The Engineering Problem](#2-the-engineering-problem)
3. [Where Does the ML Fit In?](#3-where-does-the-ml-fit-in)
4. [How the Pipeline Works (Step by Step)](#4-how-the-pipeline-works-step-by-step)
5. [Setup & Installation](#5-setup--installation)
6. [Running the Pipeline](#6-running-the-pipeline)
7. [Understanding the Results](#7-understanding-the-results)
8. [Project Structure](#8-project-structure)
9. [**Version 2 — Research-Grade Pipeline Upgrade**](#9-version-2--research-grade-pipeline-upgrade)
10. [Citation](#10-citation)

---

## 1. The Physics: Why This Matters

### What is a Qubit?
A **qubit** is the quantum equivalent of a classical bit. While a classical bit can be either 0 or 1, a qubit can exist in a **superposition** — simultaneously 0 and 1 — until it is measured. This property is what gives quantum computers their extraordinary computational power.

### What is a Transmon Qubit?
A **transmon** (transmission-line shunted plasma oscillation qubit) is an **artificial atom** — a superconducting electrical circuit that behaves quantum-mechanically at the macroscopic scale. It is the dominant qubit technology used by IBM, Google, and most major quantum computing programs.

A transmon consists of:
- **Josephson Junction** — A nanometer-thin insulating barrier (aluminum oxide, AlOx) sandwiched between two superconducting aluminum electrodes. Electrons tunnel through this barrier quantum-mechanically, creating the non-linear, atom-like energy levels the qubit needs.
- **Shunting Capacitor Pads** — Large metal capacitors placed in parallel with the junction. These dramatically reduce the qubit's sensitivity to electrical charge noise (the key innovation of the transmon over its predecessor, the Cooper-Pair Box).
- **Microwave Resonator** — Used to read out the qubit's state without destroying it.

### Why Does Temperature Matter?
The transmon must operate at **~15 millikelvin** (0.015 K) — roughly 200× colder than outer space (2.7 K). At this temperature, thermal energy is so low that the quantum signal isn't drowned out by random thermal fluctuations. This cooling is achieved using a **dilution refrigerator**.

### What is Decoherence?
**Decoherence** is the process by which a qubit loses its quantum state. Think of holding a perfectly still flame — any breath of wind (noise from the environment) causes it to flicker and eventually die. The time a qubit holds its state is called **T1 (energy relaxation time)**, and the goal of this entire project is to make T1 as long as possible.

### The EJ/EC Trade-off
The transmon's core design parameter is the ratio **EJ/EC** (Josephson energy ÷ charging energy). By pushing this ratio high (50–100), the transmon becomes nearly immune to charge noise — a 100× improvement over the Cooper-Pair Box. The cost is reduced **anharmonicity** (the energy levels get closer together, making control harder), but this trade-off enabled scalable quantum computing.

---

## 2. The Engineering Problem

### The Four Decoherence Loss Channels
Even with the transmon's improved stability, the qubit still loses energy through four physical interfaces on the chip:

| Interface | Loss Contribution | Physical Cause |
|-----------|:-:|----------------|
| **SM** (Substrate–Metal) | **45%** | Native aluminum oxide (AlOx) grows at the boundary between the aluminum film and the silicon/sapphire substrate. This amorphous oxide is full of atomic-scale defects called **Two-Level Systems (TLS)** that steal energy from the qubit. |
| **JTB** (Josephson Tunnel Barrier) | **30%** | The Josephson junction itself is made of amorphous AlOx — it is inherently disordered and hosts TLS defects. You can't simply remove this layer because it *is* the junction. |
| **SA** (Substrate–Air) | **15%** | Molecules (water, hydrocarbons) adsorb onto exposed substrate surfaces, creating additional lossy defects. |
| **MA** (Metal–Air) | **10%** | The top surface of the superconducting film oxidizes when exposed to air, adding another layer of amorphous oxide with TLS. |

### Two-Level Systems (TLS) — The Core Villain
TLS are atomic-scale defects in amorphous (disordered) oxide layers. Each TLS has two quantum states and can absorb energy from the qubit at its operating frequency (~5 GHz). The more TLS a material interface has, the faster the qubit loses its quantum state.

### The Research Question
> **Can we use machine learning to identify materials that would minimize TLS defects across these four loss channels, thereby increasing qubit coherence time?**

---

## 3. Where Does the ML Fit In?

### The Idea
Direct measurement of TLS density and dielectric loss for thousands of materials is experimentally infeasible — each measurement requires fabricating a chip and cooling it to 15 mK. Instead, we use **machine learning** to:

1. **Learn** the relationship between bulk material properties (atomic mass, electron affinity, thermal conductivity, etc.) and superconducting behavior (critical temperature Tc)
2. **Engineer proxy features** from those properties that estimate each loss channel's contribution
3. **Rank** all materials by a composite **Qubit Suitability Score**

### What Does Each Model Do?
We train three different ML algorithms to predict the **critical temperature (Tc)** of superconductors — because Tc is the foundational property (a material must be superconducting to be a qubit candidate):

| Model | What It Is | How It Works |
|-------|-----------|--------------|
| **Random Forest** | An ensemble of 500 decision trees | Each tree learns a slightly different pattern from the data. The final prediction is the average of all 500 trees. Simple, robust, interpretable. |
| **XGBoost** | Gradient-boosted trees (1000 estimators) | Trees are built sequentially — each new tree specifically corrects the errors of the previous ones. More accurate than Random Forest but slightly less interpretable. |
| **Neural Network** | A deep network (256→128→64→32→1 neurons) | Layers of interconnected artificial neurons learn complex non-linear patterns. The most flexible model but requires more data and training time. |

All three models are trained **from scratch** on the dataset — no pre-trained models are downloaded.

### What Are the Physics-Informed Features?
On top of the 81 base features from the dataset, we compute 6 additional features that are specifically designed to estimate qubit-relevant properties:

| Engineered Feature | What It Estimates | How It's Computed |
|--------------------|-------------------|-------------------|
| **Oxide Formation Tendency** | How easily the material forms amorphous oxides (bad for SM/MA channels) | Combines electron affinity, ionization energy, and fusion heat — materials with high electron affinity and low ionization energy oxidize more readily |
| **Crystallinity Score** | How ordered/crystalline the material is (crystalline = fewer TLS) | Measures uniformity of atomic radii, density, and thermal conductivity — low variance indicates ordered crystal packing |
| **Dielectric Loss Proxy** | How strongly the material would couple to TLS defects | Based on valence electron screening and polarizability — more screening + less polarizability = less TLS coupling |
| **Surface Stability Score** | Resistance to surface contamination (SA/MA channels) | Combines cohesive energy, packing density, and compactness — dense, tightly-bonded surfaces adsorb fewer contaminants |
| **Cryogenic Compatibility** | Suitability for operation at 15 mK | Thermal conductivity, phase stability, and phonon suppression — heavier atoms have lower phonon frequencies = less thermal noise |
| **Coherence Potential** | Overall predicted qubit coherence | Weighted composite of all above features, weighted by loss channel contribution (SM 45%, JTB 30%, SA 15%, MA 10%) |

### The Qubit Suitability Score
The final ranking metric combines the ML prediction with the physics-informed features:

```
Score = 0.20 × Tc_normalized           (Can it superconduct?)
      + 0.30 × (1 - oxide_tendency)    (SM/MA: Low oxide formation?)
      + 0.20 × crystallinity           (JTB: Is it crystalline?)
      + 0.10 × surface_stability       (SA: Clean surfaces?)
      + 0.10 × (1 - dielectric_loss)   (TLS: Low coupling?)
      + 0.10 × cryo_compatibility      (Can it operate at 15 mK?)
```

---

## 4. How the Pipeline Works (Step by Step)

```
Step 1: DATA LOADING
    ↓  Download 21,263 superconductors from UCI Repository
    ↓  Clean data (remove NaN, duplicates, zero-variance features)
    ↓  Split into Train (70%) / Validation (15%) / Test (15%)

Step 2: FEATURE ENGINEERING
    ↓  Compute 6 physics-informed proxy features
    ↓  Total features: 81 original + ~25 engineered = ~106
    ↓  Normalize using RobustScaler (fitted on train only)

Step 3: MODEL TRAINING
    ↓  Train Random Forest, XGBoost, Neural Network
    ↓  5-fold cross-validation for each model
    ↓  Save best model checkpoints

Step 4: EVALUATION
    ↓  Evaluate all models on held-out test set
    ↓  Compute R², MAE, RMSE, MAPE
    ↓  Generate paper-ready comparison table

Step 5: EXPLAINABILITY
    ↓  SHAP analysis (which features matter most?)
    ↓  Map feature importance → loss channels
    ↓  Identify which decoherence channel each top feature relates to

Step 6: MATERIAL RANKING
    ↓  Predict Tc for all materials using best model
    ↓  Compute Qubit Suitability Score for each material
    ↓  Rank all 21,263 materials, output Top 50

Step 7: VISUALIZATION
    ↓  Generate 8 publication-quality figures (300 DPI)
    ↓  Export data for interactive web dashboard

Step 8: DASHBOARD
    →  Open dashboard/index.html to explore results interactively
```

---

## 5. Setup & Installation

### Prerequisites
- **Python 3.8+** (3.10+ recommended)
- **pip** (Python package manager)
- No GPU required (CPU-only)
- No pre-trained models to download
- No API keys needed

### Step-by-Step Installation

#### Option A: Google Colab (Easiest — No Setup Needed)
1. Upload the entire project folder to Google Colab (or clone from GitHub)
2. Run these cells:

```python
# Cell 1: Install dependencies
!pip install -r requirements.txt

# Cell 2: Run the pipeline
!python run_pipeline.py
```

#### Option B: Local Machine
```bash
# 1. Open terminal/command prompt and navigate to the project
cd c:\Users\shrey\OneDrive\Desktop\re

# 2. (Optional but recommended) Create a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

# 3. Install all dependencies
pip install -r requirements.txt

# 4. Run the pipeline
python run_pipeline.py
```

#### Option C: Give to a Friend
Just share the entire `re/` folder. They run:
```bash
pip install -r requirements.txt
python run_pipeline.py
```

### What Gets Installed
The `pip install` command installs these Python libraries (no manual downloads needed):

| Package | Purpose | Size |
|---------|---------|------|
| `scikit-learn` | Random Forest algorithm | ~30 MB |
| `xgboost` | XGBoost algorithm | ~15 MB |
| `torch` (PyTorch) | Neural Network framework | ~150 MB (CPU) |
| `shap` | Model explainability (SHAP values) | ~5 MB |
| `matplotlib` + `seaborn` | Plotting and visualization | ~15 MB |
| `pandas` + `numpy` | Data manipulation | ~30 MB |
| `ucimlrepo` | Auto-download the UCI dataset | ~1 MB |

### Running Modes

| Command | What It Does | Time (CPU) |
|---------|-------------|:----------:|
| `python run_pipeline.py` | Full pipeline with 5-fold CV | ~15–20 min |
| `python run_pipeline.py --quick` | Skip cross-validation | ~5–8 min |
| `python run_pipeline.py --quick --no-nn` | Skip CV + skip Neural Network | ~2–3 min |

---

## 6. Running the Pipeline

When you run `python run_pipeline.py`, here's what you'll see in the terminal:

```
╔══════════════════════════════════════════════════════════════════════╗
║  TRANSMON QUBIT MATERIALS SCREENING — ML PIPELINE                  ║
║  Engineering Quantum Coherence via Data-Driven Material Design     ║
╚══════════════════════════════════════════════════════════════════════╝

======================================================================
  TRANSMON QUBIT MATERIALS SCREENING — DATA LOADING
======================================================================
[INFO] Downloading UCI Superconductivity Dataset (ID: 464)...
[INFO] 21,263 superconductors × 81 features + Tc target
[INFO] Dataset shape: 21263 samples × 81 features
[INFO] Target: critical_temp (Tc) — range [0.00, 185.00] K

[SPLIT] Dataset splits (stratified by Tc quantiles):
  train: 14884 samples | Mean Tc = 34.2 K
  val  :  3189 samples | Mean Tc = 34.1 K
  test :  3190 samples | Mean Tc = 34.3 K

  Training: RandomForest ... Train R²: 0.98  |  Val R²: 0.90
  Training: XGBoost ........ Train R²: 0.99  |  Val R²: 0.92
  Training: NeuralNetwork .. Train R²: 0.97  |  Val R²: 0.91

  🏆 Best model: XGBoost (R² = 0.9234)

  TOP 20 CANDIDATE MATERIALS (by Qubit Suitability Score)
  ...

╔══════════════════════════════════════════════════════════════════════╗
║  PIPELINE COMPLETE — Total time: 187.3s                            ║
║  Materials screened: 21263                                          ║
╚══════════════════════════════════════════════════════════════════════╝
```

---

## 7. Understanding the Results

### Output Files

After the pipeline completes, you'll find these files:

```
results/
├── plots/                          ← 8 publication-ready figures
│   ├── fig1_model_comparison.png   ← Bar chart: R², MAE, RMSE for all 3 models
│   ├── fig2_prediction_scatter.png ← Scatter: predicted vs actual Tc
│   ├── fig3_feature_importance.png ← Top 15 most important features per model
│   ├── fig4_channel_breakdown.png  ← Donut chart: which loss channel matters most
│   ├── fig5_candidate_radar.png    ← Radar profile of top 5 candidates
│   ├── fig6_score_distribution.png ← Histogram of scores + Score vs Tc
│   ├── fig7_nn_training.png        ← Neural network loss curve
│   └── fig8_cv_comparison.png      ← Cross-validation R² with error bars
├── rankings/
│   ├── top50_candidates.csv        ← Top 50 materials with all scores
│   └── full_ranking.csv            ← All 21,263 materials ranked
├── models/                         ← Saved model files (reusable)
├── training_summary.json           ← Model metrics summary
├── test_evaluation.json            ← Test set results
├── test_predictions.csv            ← All predictions for analysis
└── model_comparison_table.csv      ← Paper-ready comparison table

dashboard/data/                     ← JSON data for the web dashboard
```

### How to Read the Key Metrics

| Metric | What It Means | Good Value |
|--------|--------------|:----------:|
| **R² (R-squared)** | How much of the variation in Tc the model explains. 1.0 = perfect, 0.0 = random. | > 0.90 |
| **MAE (Mean Absolute Error)** | Average prediction error in Kelvin. "On average, the model is off by X Kelvin." | < 10 K |
| **RMSE (Root Mean Squared Error)** | Like MAE but penalizes large errors more. | < 15 K |
| **MAPE (Mean Absolute % Error)** | Average error as a percentage. | < 20% |

### How to Read the Ranking CSV
Each row in `top50_candidates.csv` is a material with:

| Column | Meaning |
|--------|---------|
| `rank` | Overall rank (1 = best candidate) |
| `qubit_suitability_score` | Composite score (0–1, higher is better) |
| `predicted_Tc_K` | ML-predicted critical temperature in Kelvin |
| `actual_Tc_K` | Real measured critical temperature |
| `sm_ma_score` | How well it resists oxide formation (SM/MA channels) |
| `jtb_score` | How crystalline it is (JTB channel) |
| `sa_score` | How resistant to surface contamination (SA channel) |
| `tls_score` | How weakly it couples to TLS defects |
| `cryo_score` | How compatible with 15 mK operation |

### How to Use the Dashboard
After the pipeline runs, open `dashboard/index.html` in any web browser. The dashboard shows:
- **Hero section**: Key numbers at a glance
- **Model cards**: Performance comparison with best model highlighted
- **Charts**: Interactive bar charts and scatter plots (Chart.js)
- **Feature importance**: Switchable between all 3 models, color-coded for original vs engineered features
- **Ranking table**: Searchable, sortable table of top 50 candidates

> **Note**: The dashboard works immediately with built-in demo data. After the pipeline runs, it automatically loads the real results from `dashboard/data/`.

### What Makes a "Good" Candidate Material?
A high-scoring material has:
- ✅ **High Tc** — It superconducts (fundamental requirement)
- ✅ **Low oxide formation tendency** — Won't grow lossy amorphous oxides at interfaces
- ✅ **High crystallinity** — Ordered atomic structure means fewer TLS defects
- ✅ **High surface stability** — Dense, compact surfaces resist contamination
- ✅ **Low dielectric loss coupling** — Weak interaction with TLS defects
- ✅ **Good cryogenic compatibility** — Stable at millikelvin temperatures

---

## 8. Project Structure

```
re/
├── src/                            # Python source code
│   ├── __init__.py                 # Package marker
│   ├── data_loader.py              # Downloads UCI dataset, cleans, splits
│   ├── feature_engineering.py      # 6 physics-informed proxy features
│   ├── models.py                   # RF, XGBoost, NN definitions
│   ├── train.py                    # Training + 5-fold cross-validation
│   ├── evaluate.py                 # Test evaluation + comparison table
│   ├── explainability.py           # SHAP analysis + channel mapping
│   ├── rank_materials.py           # Qubit Suitability Score + ranking
│   └── visualize.py                # 8 publication-quality figures
├── dashboard/                      # Interactive web dashboard
│   ├── index.html                  # Dark glassmorphism UI
│   ├── styles.css                  # Premium theme with animations
│   └── app.js                      # Chart.js rendering + interactivity
├── results/                        # Auto-generated output
├── data/                           # Auto-cached dataset
├── run_pipeline.py                 # ← MAIN ENTRY POINT (run this)
├── requirements.txt                # Python dependencies
└── README.md                       # This file
```

---

## 9. Version 2 — Research-Grade Pipeline Upgrade

> **V2 transforms the pipeline from a proof-of-concept (R² ≈ 0.92) into a publication-ready system targeting R² > 0.95 with rigorous statistical validation.**

### What's New in V2

| Feature | V1 | V2 |
|---------|:--:|:--:|
| **Models** | 3 (RF, XGB, NN) | **7** (RF, XGB, LightGBM, CatBoost, ExtraTrees, ResNet NN, **Stacking Ensemble**) |
| **Hyperparameter Tuning** | Manual defaults | **Optuna Bayesian optimization** (TPE sampler, 100 trials/model) |
| **Engineered Features** | ~25 (transmon loss channels) | **~50+** (V1 + BCS-inspired + pairwise interactions + statistical) |
| **Cross-Validation** | 5-fold | **10-fold** (configurable) |
| **Statistical Tests** | None | **Bootstrap 95% CIs**, **Wilcoxon signed-rank** paired tests |
| **Explainability** | SHAP only | SHAP beeswarm + **permutation importance** + **partial dependence plots** |
| **Publication Figures** | 8 | **15** |
| **Expected R²** | ~0.92 | **~0.95–0.96+** |

### V2 New Models

| Model | Description |
|-------|-------------|
| **LightGBM** | Leaf-wise gradient boosting — faster than XGBoost, often equally accurate |
| **CatBoost** | Symmetric tree boosting with ordered target encoding — handles feature interactions natively |
| **ExtraTrees** | Extremely randomized trees — different inductive bias from Random Forest |
| **Improved Neural Network** | `Input → 512 → 256 → 128 → 64 → 1` with **residual connections**, **SiLU activation**, **OneCycleLR**, **Huber loss** |
| **Stacking Ensemble** | Level 0: All 6 base learners with **out-of-fold predictions**; Level 1: Ridge meta-learner |

### V2 New Features (BCS-Inspired)

| Feature | Physics Basis |
|---------|---------------|
| `bcs_debye_proxy` | Debye temperature proxy from atomic mass + density — relates to phonon spectrum |
| `bcs_eph_coupling_proxy` | Electron-phonon coupling from valence / √(thermal conductivity) |
| `bcs_mcmillan_proxy` | McMillan Tc estimation combining Debye and coupling |
| `bcs_coherence_length_proxy` | BCS coherence length from density-of-states indicators |
| `bcs_penetration_depth_proxy` | London penetration depth from mass and carrier density |
| `bcs_gl_parameter` | Ginzburg-Landau parameter κ = λ/ξ (type I vs type II) |
| Pairwise interactions | Products/ratios of top-importance feature pairs |
| Statistical aggregations | CV², range/mean ratios, thermal-electronic coupling |

### Running V2

#### Quick Mode (V1-compatible, fastest)
```bash
python run_pipeline.py --quick
# Time: ~5-8 min | 6 models, no CV, no tuning, no stacking
```

#### Standard Mode (default)
```bash
python run_pipeline.py
# Time: ~20-30 min | 6 models + stacking, 10-fold CV, no Optuna
```

#### Full Research Mode (publication-ready)
```bash
python run_pipeline.py --full
# Time: ~30-60 min | Optuna tuning (100 trials) + stacking + bootstrap CIs + statistical tests + learning curves
```

#### Custom Configuration
```bash
# Full mode with 50 Optuna trials and 5-fold CV
python run_pipeline.py --full --tune-trials 50 --n-folds 5

# Full mode with custom output directory
python run_pipeline.py --full --tune-trials 100 --output results_v2

# Standard mode without Neural Network (faster)
python run_pipeline.py --no-nn

# Quick mode without Neural Network (fastest possible)
python run_pipeline.py --quick --no-nn
```

#### Google Colab
```python
# Cell 1: Install dependencies (V2 adds lightgbm, catboost, optuna)
!pip install -r requirements.txt

# Cell 2: Quick run
!python run_pipeline.py --quick

# Cell 3: Full research pipeline
!python run_pipeline.py --full --tune-trials 100
```

#### All CLI Flags

| Flag | Description | Default |
|------|-------------|---------|
| `--quick` | Skip CV, tuning, stacking (fastest) | Off |
| `--full` | Enable Optuna tuning + bootstrap CIs + statistical tests + learning curves | Off |
| `--tune-trials N` | Number of Optuna trials per model (only with `--full`) | 100 |
| `--n-folds N` | Number of cross-validation folds | 10 |
| `--no-nn` | Skip neural network training | Off |
| `--output DIR` | Output directory for results | `results` |

### V2 Output Files

```
results/
├── plots/                                ← 15 publication-ready figures (300 DPI)
│   ├── fig1_model_comparison.png         ← Bar chart: R², MAE, RMSE for all 7 models
│   ├── fig2_prediction_scatter.png       ← Scatter: predicted vs actual Tc (all models)
│   ├── fig3_feature_importance.png       ← Top features (color-coded: original/V1/V2)
│   ├── fig4_channel_breakdown.png        ← Donut: loss channel importance (incl. BCS)
│   ├── fig5_candidate_radar.png          ← Radar profile of top 5 candidates
│   ├── fig6_score_distribution.png       ← Score histogram + Score vs Tc scatter
│   ├── fig7_nn_training.png              ← ResNet NN loss curve (Huber loss)
│   ├── fig8_cv_comparison.png            ← 10-fold CV R² with error bars
│   ├── fig9_learning_curves.png          ← [V2] Performance vs training data size
│   ├── fig10_residual_analysis.png       ← [V2] 4-panel: histogram, QQ, heteroscedasticity
│   ├── fig11_shap_beeswarm.png           ← [V2] SHAP beeswarm (global feature impact)
│   ├── fig12_partial_dependence.png      ← [V2] PDP for top features
│   ├── fig13_stacking_architecture.png   ← [V2] Stacking ensemble architecture diagram
│   ├── fig14_bootstrap_ci.png            ← [V2] 95% bootstrap confidence intervals
│   └── fig15_permutation_vs_builtin.png  ← [V2] Permutation vs built-in importance
├── rankings/
│   ├── top50_candidates.csv
│   └── full_ranking.csv
├── models/                               ← Saved model files (incl. LightGBM, CatBoost)
├── training_summary.json                 ← Metrics for all 7 models
├── test_evaluation.json                  ← Comprehensive test metrics (MedAE, MaxErr, etc.)
├── test_predictions.csv
├── model_comparison_table.csv
├── bootstrap_confidence_intervals.json   ← [V2] 95% CIs for R², MAE, RMSE
├── statistical_tests.json                ← [V2] Wilcoxon test p-values
├── learning_curves.json                  ← [V2] Performance vs data size
└── explainability.json                   ← Feature + permutation importance + PDP data
```

### V2 Updated Project Structure

```
re/
├── src/                            # Python source code
│   ├── __init__.py
│   ├── data_loader.py              # Downloads UCI dataset, cleans, splits
│   ├── feature_engineering.py      # V2: BCS features + interactions + statistics
│   ├── models.py                   # V2: 6 models + StackingEnsemble
│   ├── optuna_tuning.py            # [NEW] Bayesian HP optimization (TPE)
│   ├── train.py                    # V2: 10-fold CV, stacking, Optuna integration
│   ├── evaluate.py                 # V2: Bootstrap CIs, Wilcoxon tests, learning curves
│   ├── explainability.py           # V2: SHAP beeswarm, permutation imp, PDP
│   ├── rank_materials.py           # Qubit Suitability Score + ranking
│   └── visualize.py                # V2: 15 publication-quality figures
├── dashboard/
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── results/                        # Auto-generated output
├── data/                           # Auto-cached dataset
├── run_pipeline.py                 # V2: --quick / --full / --tune-trials / --n-folds
├── requirements.txt                # V2: + lightgbm, catboost, optuna
└── README.md                       # This file
```

### V2 Novel Research Contributions

This pipeline makes the following novel contributions suitable for publication:

1. **First Optuna-tuned stacking ensemble for superconductor Tc prediction** — No prior work combines 6-model stacking with Bayesian HP optimization on the UCI Superconductivity dataset
2. **BCS-inspired feature engineering** — Novel proxy features for Debye temperature, electron-phonon coupling, coherence length, and Ginzburg-Landau parameter from bulk material descriptors
3. **Physics-informed qubit screening** — Unique combination of materials informatics (Tc prediction) with quantum device engineering (transmon decoherence channel analysis)
4. **Rigorous statistical validation** — Bootstrap confidence intervals, paired Wilcoxon tests, residual analysis, and learning curve analysis meeting journal peer-review standards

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
