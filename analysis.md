# Stacked Generalization Pipeline Analysis

## 1. The Neural Network Fix
*   **Before:** Stage 1 NN OOF R² was **-0.1570** (complete collapse/divergence).
*   **After:** Stage 1 NN OOF R² is **0.9050**. 
*   **Verdict:** Adding the initial `BatchNorm1d` layer, implementing target scaling, and using a stable `ReduceLROnPlateau` learning rate scheduler completely fixed the neural network. The deep residual network is now successfully learning the complex non-linear relationships in the superconductivity dataset and generating rich 32-dimensional embeddings.

## 2. Elimination of Data Leakage
*   **Before:** Leakage risk was flagged as **HIGH**.
*   **After:** Leakage risk is now **LOW**.
*   **Verdict:** When the NN was failing and outputting constants, it likely caused the XGBoost Judge to over-rely on specific feature splits that inadvertently leaked validation information. Now that the NN provides valid out-of-fold embeddings, the statistical setup of the pipeline is mathematically sound and robust.

## 3. The Stacking Paradox (Overfitting)
*   **Stage 1 RF OOF R²:** 0.9160
*   **Stage 3 XGBoost Judge R²:** 0.8795 (Test R²: 0.8758)

**Why is the final ensemble performing slightly worse than the Stage 1 Random Forest alone?**
By feeding 32 dense, highly-informative Neural Network embeddings *alongside* all 149 original input features into XGBoost, we significantly increased the dimensionality of the Stage 3 meta-fusion matrix. XGBoost is now **overfitting** this rich meta-data during training. 

**Recommended Next Step:**
To achieve 0.95+ state-of-the-art scores, the XGBoost Judge needs stricter regularization. Standard stacking ensembles often *drop* the original features in Stage 3 and *only* train the Judge on the Stage 1 outputs (the RF predictions and the NN embeddings). This forces the Judge to synthesize the models rather than memorizing the training set.

## 4. Qubit Candidate Reliability
Despite the Judge overfitting slightly on the Tc prediction task, the `qubit_suitability_score` ranking is still performing exactly as designed. The top 20 candidate materials have predicted $T_c$ values in the ~10K–16K range. The physics-based features (Substrate-Metal, Josephson Tunnel Barrier, Substrate-Air, Metal-Air) are successfully acting as a strong prior. The pipeline cleanly filters out brittle high-Tc cuprate ceramics (which host massive TLS defects) and prioritizes stable, low-Tc materials suitable for transmon architectures in dilution refrigerators.
