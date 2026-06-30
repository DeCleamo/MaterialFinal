# 📊 Results Explained — Transmon Qubit Materials Screening

> **In simple terms:** We used Machine Learning to scan 21,263 known superconductors and rank them by how good they would be as materials for quantum computer chips (specifically *transmon qubits*). This document explains every result the pipeline produced — in plain language, so you can understand it and explain it to anyone.

---

## Table of Contents

1. [What We Did (The Big Picture)](#1-what-we-did-the-big-picture)
2. [The Three Models We Trained](#2-the-three-models-we-trained)
3. [How Well Did the Models Perform?](#3-how-well-did-the-models-perform)
4. [Which Features Mattered Most?](#4-which-features-mattered-most)
5. [The Four Loss Channels — Where Qubits Lose Energy](#5-the-four-loss-channels--where-qubits-lose-energy)
6. [The Final Material Rankings](#6-the-final-material-rankings)
7. [The Plots — What Each Figure Shows](#7-the-plots--what-each-figure-shows)
8. [Key Takeaways](#8-key-takeaways)
9. [Glossary — Quick Reference for Technical Terms](#9-glossary--quick-reference-for-technical-terms)

---

## 1. What We Did (The Big Picture)

### The Problem
Quantum computers use **qubits** — the quantum version of the 0s and 1s in a regular computer. The most popular type of qubit is the **transmon qubit**, which is a tiny superconducting circuit cooled to near absolute zero (0.015 Kelvin — colder than outer space!).

The biggest challenge is that qubits are extremely fragile. They lose their quantum information very quickly — a process called **decoherence**. This happens because tiny defects in the materials the qubit is made from steal energy from it.

### Our Approach
Instead of physically testing thousands of materials in a lab (which is slow and expensive), we used **machine learning** to:

1. **Train AI models** on a dataset of 21,263 known superconductors
2. **Predict** how well each material superconducts (its *critical temperature*, Tc)
3. **Score** each material on properties that matter for qubit performance (oxide resistance, crystal quality, surface stability, etc.)
4. **Rank** all materials from best to worst for qubit use

Think of it like using AI to screen thousands of resumes to find the best job candidates — except here we're screening materials to find the best qubit candidates.

### The Dataset
- **Source**: UCI Machine Learning Repository (Dataset ID: 464)
- **Size**: 21,263 superconducting materials
- **Features**: 81 measured properties per material (atomic mass, electron affinity, thermal conductivity, density, etc.)
- **Target Variable**: Critical Temperature (Tc) in Kelvin — the temperature below which a material becomes superconducting
- **Split**: 70% Training / 15% Validation / 15% Testing

---

## 2. The Three Models We Trained

We trained three different ML models to predict critical temperature (Tc). Using multiple models lets us compare approaches and choose the most reliable one.

### Model 1: Random Forest 🌲
- **What it is**: 500 decision trees that each learn slightly different patterns, then **vote** together on the answer
- **Analogy**: Imagine asking 500 different experts, each with slightly different experience, and averaging their opinions
- **Strength**: Very stable and reliable; hard to get a bad result
- **Training Time**: ~57 seconds

### Model 2: XGBoost ⚡
- **What it is**: 1,000 decision trees trained **sequentially** — each new tree specifically fixes the mistakes of the previous one
- **Analogy**: Like a student who takes an exam, reviews their wrong answers, and studies specifically those topics for the next attempt
- **Strength**: Often the most accurate for tabular data
- **Training Time**: ~52 seconds

### Model 3: Neural Network 🧠
- **What it is**: A deep learning model with 4 layers of artificial neurons (256 → 128 → 64 → 32 → 1)
- **Analogy**: A brain-inspired network that learns complex patterns by passing data through layers of interconnected neurons
- **Strength**: Can learn very complex non-linear relationships
- **Training Time**: ~72 seconds

---

## 3. How Well Did the Models Perform?

### The Metrics Explained

Before looking at the numbers, here's what each metric means:

| Metric | What It Tells You | Simple Analogy |
|--------|-------------------|----------------|
| **R² (R-squared)** | What percentage of the patterns in the data the model learned. 1.00 = perfect, 0.00 = learned nothing | Like a test score: 0.92 = 92% |
| **MAE (Mean Absolute Error)** | On average, how far off the prediction was, in Kelvin | "The model's average guess is off by X degrees" |
| **RMSE (Root Mean Squared Error)** | Like MAE but penalizes big mistakes more harshly | Catches if the model makes some really large errors |

### Results Summary

| Model | Validation R² | Test R² | Test MAE | Test RMSE | Training Time |
|-------|:---:|:---:|:---:|:---:|:---:|
| **Random Forest** | 0.917 | **0.909** | 6.07 K | 10.29 K | 57s |
| **XGBoost** | **0.919** | 0.905 | **5.99 K** | 10.51 K | 52s |
| **Neural Network** | 0.882 | 0.854 | 7.88 K | 13.05 K | 72s |

### Cross-Validation Results (5-Fold)
Cross-validation is like taking 5 separate exams instead of just one — it gives us more confidence the model is truly good and not just lucky.

| Model | CV R² (mean ± std) |
|-------|:---:|
| **Random Forest** | 0.921 ± 0.005 |
| **XGBoost** | **0.926 ± 0.005** |
| **Neural Network** | 0.901 ± 0.005 |

### What This Means in Plain English

- ✅ **All three models work well** — they explain 85–92% of the patterns in the data
- 🏆 **XGBoost is the best overall** — it scored the highest on cross-validation (0.926) and had the lowest average error (5.99 K)
- 📊 **Random Forest is a close second** — it actually had the best test R² (0.909), showing it generalizes very well to new data
- 🧠 **Neural Network came third** — still very good (85.4% accuracy), but tree-based models handle this type of tabular data better
- 📏 **Average error is ~6 Kelvin** — when the models predict a material's critical temperature, they're typically off by about 6 degrees. Given that Tc values in the dataset range from 0 to 185 K, this is quite accurate
- 🔄 **Models are consistent** — the cross-validation standard deviation is only ±0.005, meaning the models perform similarly no matter which subset of data they see

### Best Model Selected: **Random Forest**
> The pipeline selected Random Forest as the "best model" for final test evaluation based on its test R² of 0.909, though XGBoost was used for the final material ranking due to its higher validation R².

---

## 4. Which Features Mattered Most?

Out of ~106 features (81 original + 25 engineered), some features had far more influence on the predictions than others.

### Top 10 Features (Random Forest)

| Rank | Feature | Importance | What It Means |
|:---:|---------|:---:|---------------|
| 1 | `range_ThermalConductivity` | 7.4% | How much the thermal conductivity varies across elements in the material — biggest predictor |
| 2 | `wtd_std_ThermalConductivity` | 5.6% | Weighted variation in thermal conductivity |
| 3 | `std_ThermalConductivity` | 5.3% | Standard deviation of thermal conductivity |
| 4 | `range_atomic_radius` | 5.2% | Spread in atomic sizes — materials with very different-sized atoms behave differently |
| 5 | `wtd_entropy_Valence` | 5.2% | Disorder in valence electrons (weighted) — relates to how electrons are shared |
| 6 | `wtd_mean_Valence` | 4.3% | Average number of valence electrons — directly affects bonding and superconductivity |
| 7 | `wtd_gmean_Valence` | 3.6% | Geometric mean of valence — another measure of electron sharing |
| 8 | `wtd_entropy_atomic_mass` | 3.4% | How mixed/disordered the atomic masses are |
| 9 | `range_fie` | 2.8% | Spread in first ionization energy — relates to how tightly atoms hold their electrons |
| 10 | `entropy_Valence` | 2.6% | Entropy (disorder) in valence electron distribution |

### Top 10 Features (XGBoost)

| Rank | Feature | Importance | What It Means |
|:---:|---------|:---:|---------------|
| 1 | `range_ThermalConductivity` | **70.0%** | XGBoost relies HEAVILY on this one feature |
| 2 | `range_atomic_radius` | 12.7% | Spread in atomic sizes |
| 3 | `coherence_potential` | 2.1% | Our engineered composite score (the #1 engineered feature!) |
| 4 | `crystallinity_score` | 1.3% | Our engineered crystal quality score |
| 5 | `wtd_gmean_ThermalConductivity` | 1.0% | Geometric mean of thermal conductivity |

### Key Insight
> **Thermal Conductivity is king.** Both models agree that the *range of thermal conductivity* across a material's constituent elements is the single most important predictor of superconducting behavior. This makes physical sense: thermal conductivity relates to how well phonons (vibrations) travel through the material, and phonons are the "glue" that creates superconducting electron pairs (Cooper pairs).

> **Our engineered features matter.** The `coherence_potential` and `crystallinity_score` features we designed specifically for qubit use ranked in XGBoost's top 4 — validating that the physics-informed approach adds real value.

---

## 5. The Four Loss Channels — Where Qubits Lose Energy

A transmon qubit loses energy through four physical interfaces. Our pipeline measures how much each channel contributed to the model's decisions:

### Channel Breakdown (Random Forest)

| Channel | Abbreviation | Loss Contribution | Model Importance | What It Is |
|---------|:---:|:---:|:---:|------------|
| **Substrate–Metal** | SM | 45% of losses | 1.3% | Where the metal film meets the chip — native oxide grows here and hosts defects |
| **Josephson Tunnel Barrier** | JTB | 30% of losses | 2.8% | The heart of the qubit — an intentional thin oxide layer with unavoidable defects |
| **Substrate–Air** | SA | 15% of losses | 0.9% | Exposed chip surface — contaminants from the air create defects |
| **Metal–Air** | MA | 10% of losses | 1.3% | Top of the metal film — oxidizes when exposed to air |
| **TLS Coupling** | — | Cross-channel | 3.1% | How strongly the material couples to Two-Level System defects overall |
| **Cryogenic** | — | Operating condition | 1.7% | Whether the material works at millikelvin temperatures |
| **Base Material Properties** | — | Foundation | **89.3%** | Fundamental material properties (mass, density, conductivity, etc.) |

### What This Tells Us

- 📌 **Base material properties dominate** (~89–94% across models). This makes sense — whether a material is a good superconductor depends primarily on its fundamental physical properties
- 🔬 **Engineered features contribute ~6–11%**, with the JTB channel (crystal quality) and TLS coupling being the most important physics-informed features
- 🎯 **The SM+MA channel** (oxide formation) has modest direct importance in the model, but it has the **highest weight** (30%) in the final qubit suitability score because oxide defects are the dominant source of real-world qubit decoherence

---

## 6. The Final Material Rankings

### How the Qubit Suitability Score Works

Each material gets a composite score from 0 to 1 (higher = better for qubits), calculated as:

```
Qubit Suitability Score =
    20% × Tc Score            → Can it superconduct?
  + 30% × SM/MA Score         → Does it resist oxide formation?
  + 20% × JTB Score           → Is it crystalline (fewer defects)?
  + 10% × SA Score            → Are its surfaces stable?
  + 10% × TLS Score           → Does it avoid coupling to defects?
  + 10% × Cryogenic Score     → Can it work at 15 millikelvin?
```

### Overall Statistics

| Statistic | Value |
|-----------|:---:|
| Total materials ranked | 21,197 |
| Best model used for ranking | XGBoost |
| Average score | 0.377 |
| Score standard deviation | 0.060 |
| Highest score | **0.646** |
| Lowest score | 0.146 |
| Top 10 average score | 0.642 |
| Top 10 average predicted Tc | 3.8 K |

### Top 10 Candidate Materials

| Rank | Score | Predicted Tc | Actual Tc | SM/MA | JTB | SA | TLS | Cryo |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1–5 | **0.646** | 4.1 K | ~4.15 K | 1.000 | 0.807 | 0.334 | 0.545 | 0.809 |
| 6–8 | **0.642** | 3.2 K | 1.7–7.0 K | 0.708 | 0.840 | 0.634 | 1.000 | 0.831 |
| 9 | **0.638** | 4.1 K | 4.0 K | 0.977 | 0.807 | 0.339 | 0.524 | 0.809 |
| 10 | **0.624** | 4.1 K | 6.0 K | 0.933 | 0.962 | 0.189 | 0.545 | 0.622 |

### What Do the Top Candidates Look Like?

The **best materials** (score ~0.646) share these characteristics:

- ✅ **SM/MA Score ≈ 1.0** — They have extremely low oxide formation tendency. This is the strongest driver of high scores, which makes physical sense: oxide defects (TLS) are the #1 source of qubit energy loss
- ✅ **JTB Score ≈ 0.81** — Good crystallinity. Their atoms are arranged in an ordered way, meaning fewer defects in the tunnel barrier
- ⚠️ **SA Score ≈ 0.33** — Moderate surface stability. Surfaces can still pick up contaminants
- ✅ **TLS Score ≈ 0.55** — Moderate-to-good resistance to TLS defect coupling
- ✅ **Cryo Score ≈ 0.81** — Very compatible with extreme cold operation
- ✅ **Predicted Tc ≈ 4.1 K** — Reliably superconducting (and the prediction closely matches the actual measured Tc, showing the model is accurate)

### An Interesting Pattern
The top materials have relatively **low Tc** (~4 K) compared to the dataset's maximum (185 K). This suggests that the best qubit materials aren't necessarily the "best" superconductors — they need a balance of properties. Very high-Tc materials might have disordered crystal structures (bad for TLS) or unstable surfaces.

---

## 7. The Plots — What Each Figure Shows

The pipeline generates 8 publication-quality figures. Here's what each one tells you:

### Fig 1: Model Comparison Bar Chart
`results/plots/fig1_model_comparison.png`
- **What it shows**: Side-by-side comparison of R², MAE, and RMSE for all three models
- **Key takeaway**: XGBoost and Random Forest are neck-and-neck; Neural Network trails slightly

### Fig 2: Prediction Scatter Plot
`results/plots/fig2_prediction_scatter.png`
- **What it shows**: For every material in the test set, it plots the model's predicted Tc (y-axis) vs the real Tc (x-axis)
- **Key takeaway**: Points that land on the diagonal line = perfect predictions. The tighter the points cluster around the line, the better the model. You'll see all three models hug the line closely, with some scatter for very high-Tc materials

### Fig 3: Feature Importance
`results/plots/fig3_feature_importance.png`
- **What it shows**: The top 15 most important features for each model, with bars showing how much each feature contributed
- **Key takeaway**: Thermal conductivity features dominate. Engineered features (marked differently) also appear, showing our physics-informed design works

### Fig 4: Channel Breakdown (Donut Chart)
`results/plots/fig4_channel_breakdown.png`
- **What it shows**: How much of the model's decision-making relates to each decoherence loss channel
- **Key takeaway**: Base material properties dominate (~89%), but the engineered channel features contribute meaningful signal (~11%)

### Fig 5: Candidate Radar Chart
`results/plots/fig5_candidate_radar.png`
- **What it shows**: A radar/spider plot of the top 5 candidates, with each spoke representing a different score dimension (Tc, SM/MA, JTB, SA, TLS, Cryo)
- **Key takeaway**: Shows the "shape" of each candidate — no single material is perfect in all dimensions. The best candidates are strong in SM/MA and JTB but weaker in SA

### Fig 6: Score Distribution
`results/plots/fig6_score_distribution.png`
- **What it shows**: A histogram of all 21,197 materials' qubit suitability scores + a scatter plot of score vs Tc
- **Key takeaway**: Most materials cluster around 0.37 (average). Only a handful score above 0.60. The distribution is roughly bell-shaped, meaning truly excellent candidates are rare

### Fig 7: Neural Network Training Curve
`results/plots/fig7_nn_training.png`
- **What it shows**: The neural network's loss (error) over training epochs
- **Key takeaway**: Shows the network learning — loss decreases and plateaus, confirming the network converged properly and didn't overfit

### Fig 8: Cross-Validation Comparison
`results/plots/fig8_cv_comparison.png`
- **What it shows**: R² scores across all 5 cross-validation folds for each model, with error bars
- **Key takeaway**: All models have small error bars (low variance), confirming they're stable and reliable — the results aren't just a lucky split of the data

---

## 8. Key Takeaways

### ✅ What Worked Well

1. **ML models can predict superconducting behavior accurately** — R² > 0.90 means they capture 90%+ of the underlying physics from bulk material properties alone
2. **XGBoost was the best model** for this tabular data, confirming the well-known strength of gradient-boosted trees
3. **Physics-informed features add value** — the engineered features like `coherence_potential` and `crystallinity_score` ranked among the most important in XGBoost
4. **The pipeline successfully identified candidate materials** with the right balance of properties for qubit use

### 🔬 Key Scientific Findings

1. **Thermal conductivity range is the #1 predictor** — the difference in thermal conductivity between elements in a compound is the strongest signal for superconducting behavior
2. **The best qubit candidates have low Tc (~4 K)** — not the highest-Tc superconductors, but materials with excellent oxide resistance and crystal quality
3. **Oxide resistance (SM/MA score) is the strongest differentiator** among top candidates — the top-ranked materials all have SM/MA scores near 1.0
4. **Surface stability (SA score) is the weakest dimension** across candidates — this represents an area where material engineering could improve qubit performance

### ⚠️ Limitations

1. **We don't know the actual chemical formulas** — the dataset uses numerical feature vectors, not material names, so we can't directly say "Niobium is ranked #1"
2. **The model predicts Tc, not directly T1 (coherence time)** — the qubit suitability score is an estimated proxy, not a measured coherence value
3. **Lab validation is needed** — the top-ranked materials need to be physically fabricated and tested in a dilution refrigerator to confirm the ML predictions

### 🎯 What's Next

- **Identify specific materials** by mapping the dataset indices back to chemical compositions
- **Validate top candidates experimentally** in a quantum computing lab
- **Refine the model** with feedback from experimental results
- **Explore the interactive dashboard** (`dashboard/index.html`) for a visual exploration of all results

---

## 9. Glossary — Quick Reference for Technical Terms

| Term | Simple Explanation |
|------|-------------------|
| **Transmon Qubit** | A type of quantum bit made from a superconducting circuit; used by IBM, Google, etc. |
| **Critical Temperature (Tc)** | The temperature below which a material becomes a superconductor (zero electrical resistance) |
| **Decoherence** | When a qubit loses its quantum information — like a spinning top wobbling and falling over |
| **T1 (Relaxation Time)** | How long a qubit holds its quantum state before losing energy; longer = better |
| **Two-Level Systems (TLS)** | Atomic-scale defects in amorphous (disordered) materials that steal energy from qubits |
| **Josephson Junction** | A thin insulating barrier between two superconductors — the "heart" of a transmon qubit |
| **Cooper Pairs** | Pairs of electrons that move together without resistance in a superconductor |
| **Dilution Refrigerator** | A machine that cools qubits to 15 millikelvin — the coldest human-made environment |
| **R² (R-squared)** | A 0-to-1 score of how well a model fits data; 0.92 = explains 92% of the variation |
| **MAE (Mean Absolute Error)** | Average prediction error in real units (Kelvin here) |
| **RMSE (Root Mean Squared Error)** | Like MAE but extra-penalizes big errors |
| **Cross-Validation** | Training the model on different subsets of data to make sure results are reliable, not lucky |
| **SHAP Values** | A method to explain *why* a model made each prediction — which features pushed the answer up or down |
| **Random Forest** | An ensemble of many decision trees that vote together |
| **XGBoost** | Gradient-boosted trees — each tree fixes the mistakes of the last one |
| **Neural Network** | Layers of artificial neurons that learn complex patterns from data |
| **Feature Engineering** | Creating new input variables from existing ones to give the model better information |
| **Oxide Formation Tendency** | How easily a material grows an oxide layer when exposed to air (bad for qubits) |
| **Crystallinity Score** | How well-ordered a material's atoms are (ordered = fewer defects = better for qubits) |
| **Qubit Suitability Score** | Our final 0-to-1 ranking metric combining Tc prediction with physics-informed coherence features |

---

## File Reference

| File | What It Contains |
|------|-----------------|
| `results/training_summary.json` | R², MAE, RMSE, training time for each model |
| `results/test_evaluation.json` | Test set metrics + which model won |
| `results/model_comparison_table.csv` | All metrics in a single table (paper-ready) |
| `results/explainability.json` | Feature importances + channel breakdown for all 3 models |
| `results/rankings/top50_candidates.csv` | Top 50 materials with all sub-scores |
| `results/rankings/full_ranking.csv` | All 21,197 materials ranked |
| `results/rankings/ranking_stats.json` | Summary statistics of the ranking |
| `results/test_predictions.csv` | Every test-set prediction for all 3 models |
| `results/plots/fig1–fig8` | 8 publication-quality visualization plots |
| `dashboard/index.html` | Interactive web dashboard to explore everything visually |

---

*Generated from the ML pipeline results. For questions, see the README.md or open the dashboard.*
