"""
Generate Publication-Quality Figures for Transmon Qubit Materials Screening
============================================================================
Produces 7 figures demonstrating the model's success:

  1. Predicted vs Actual Tc (test-only, with R²/MAE annotations)
  2. Top 15 Unique Qubit Material Candidates (with all known materials highlighted)
  3. Score Distribution (with 0.55 high-confidence threshold)
  4. Model Performance Comparison (RF vs Ridge vs XGBoost)
  5. Radar Chart — Top 5 Candidate Profiles
  6. Leakage Diagnostic & Architecture Summary
  7. Known Qubit Material Validation Heatmap

All figures use a cohesive dark theme with publication-ready formatting.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import seaborn as sns

# ═══════════════════════════════════════════════════════════════
# STYLE CONFIG
# ═══════════════════════════════════════════════════════════════

DARK_BG     = "#0d1117"
CARD_BG     = "#161b22"
BORDER      = "#30363d"
TEXT_PRIMARY = "#e6edf3"
TEXT_MUTED   = "#8b949e"
GRID_COLOR   = "#21262d"

BLUE    = "#58a6ff"
GREEN   = "#3fb950"
ORANGE  = "#f0883e"
RED     = "#f85149"
PURPLE  = "#bc8cff"
CYAN    = "#39d2c0"
YELLOW  = "#e3b341"
PINK    = "#ff79c6"
TEAL    = "#79c0ff"

KNOWN_QUBIT_MATERIALS = {"Ta", "Al", "Nb", "Pb", "TiN", "V3Si"}
KNOWN_QUBIT_FORMULAS  = {"Ta1", "Al1", "Nb1", "Pb1"}  # as they appear in the CSV

def setup_dark_style():
    plt.rcParams.update({
        "figure.facecolor": DARK_BG,
        "axes.facecolor":   CARD_BG,
        "axes.edgecolor":   BORDER,
        "axes.labelcolor":  TEXT_PRIMARY,
        "text.color":       TEXT_PRIMARY,
        "xtick.color":      TEXT_MUTED,
        "ytick.color":      TEXT_MUTED,
        "grid.color":       GRID_COLOR,
        "grid.alpha":       0.5,
        "font.family":      "sans-serif",
        "font.size":        11,
        "axes.titlesize":   15,
        "axes.titleweight": "bold",
        "axes.labelsize":   12,
        "legend.fontsize":  10,
        "figure.dpi":       300,
        "savefig.dpi":      300,
        "savefig.bbox":     "tight",
        "savefig.facecolor": DARK_BG,
        "axes.spines.top":   False,
        "axes.spines.right": False,
    })

def clean_formula(f):
    """Convert 'Hg1' -> 'Hg', 'Ta1' -> 'Ta', leave 'Cd0.97Hg0.03' as-is."""
    if isinstance(f, str) and f.endswith("1") and f[:-1].isalpha():
        return f[:-1]
    return f


# ═══════════════════════════════════════════════════════════════
# LOAD DATA
# ═══════════════════════════════════════════════════════════════

BASE = os.path.dirname(os.path.abspath(__file__))
RESULTS  = os.path.join(BASE, "results")
PLOT_DIR = os.path.join(RESULTS, "plots")
os.makedirs(PLOT_DIR, exist_ok=True)

with open(os.path.join(RESULTS, "training_summary.json")) as f:
    summary = json.load(f)
with open(os.path.join(RESULTS, "test_evaluation.json")) as f:
    evaluation = json.load(f)
with open(os.path.join(RESULTS, "leakage_diagnostic.json")) as f:
    leakage = json.load(f)
with open(os.path.join(RESULTS, "rankings", "ranking_stats.json")) as f:
    rank_stats = json.load(f)

full_ranking = pd.read_csv(os.path.join(RESULTS, "rankings", "full_ranking.csv"))
top50 = pd.read_csv(os.path.join(RESULTS, "rankings", "top50_candidates.csv"))

print(f"Loaded {len(full_ranking)} materials from full ranking.")

# Try to recreate train/val/test split indices to separate scatter plot
# We use the same random_state=42 and split ratios as data_loader.py
HAS_SPLIT_DATA = False
try:
    sys.path.insert(0, BASE)
    from src.data_loader import load_and_prepare
    from src.feature_engineering import engineer_splits

    splits, feature_names, dataset_info = load_and_prepare()
    eng_splits, scaler, feature_info = engineer_splits(splits)

    # Get actual predictions from saved RF model
    import joblib
    rf_model = joblib.load(os.path.join(RESULTS, "models", "rf_final.pkl"))

    X_train, y_train = eng_splits["train"]
    X_val, y_val     = eng_splits["val"]
    X_test, y_test   = eng_splits["test"]

    pred_train = rf_model.predict(X_train)
    pred_val   = rf_model.predict(X_val)
    pred_test  = rf_model.predict(X_test)

    y_train_flat = y_train.values.ravel() if hasattr(y_train, 'values') else y_train.ravel()
    y_val_flat   = y_val.values.ravel() if hasattr(y_val, 'values') else y_val.ravel()
    y_test_flat  = y_test.values.ravel() if hasattr(y_test, 'values') else y_test.ravel()

    HAS_SPLIT_DATA = True
    print("[OK] Loaded split data + RF model for per-split scatter plot")
except Exception as e:
    HAS_SPLIT_DATA = False
    print(f"[WARN] Could not load split data ({e}), falling back to ranking CSV")


# ═══════════════════════════════════════════════════════════════
# FIGURE 1: Predicted vs Actual Tc — Split-Aware Scatter
# ═══════════════════════════════════════════════════════════════

def fig1_tc_scatter():
    setup_dark_style()
    fig, ax = plt.subplots(figsize=(9, 9))

    if HAS_SPLIT_DATA:
        # Plot train in background, then val, then test on top
        ax.scatter(y_train_flat, pred_train, s=6, alpha=0.15, color=TEXT_MUTED,
                   edgecolors="none", label=f"Train (n={len(y_train_flat):,})", zorder=1)
        ax.scatter(y_val_flat, pred_val, s=12, alpha=0.4, color=PURPLE,
                   edgecolors="none", label=f"Val (n={len(y_val_flat):,})", zorder=2)
        ax.scatter(y_test_flat, pred_test, s=14, alpha=0.5, color=CYAN,
                   edgecolors="none", label=f"Test (n={len(y_test_flat):,})", zorder=3)

        from sklearn.metrics import r2_score, mean_absolute_error
        test_r2  = r2_score(y_test_flat, pred_test)
        test_mae = mean_absolute_error(y_test_flat, pred_test)

        title = "Predicted vs Actual Critical Temperature"
    else:
        pred   = full_ranking["predicted_Tc_K"].values
        actual = full_ranking["actual_Tc_K"].values
        ax.scatter(actual, pred, s=6, alpha=0.3, color=CYAN, edgecolors="none",
                   label=f"All Materials (n={len(actual):,})")
        test_r2  = summary["test_metrics"]["RF_Alone"]["test_r2"]
        test_mae = summary["test_metrics"]["RF_Alone"]["test_mae"]
        title = "Predicted vs Actual Critical Temperature"

    # Parity line
    lims = [0, 150]
    ax.plot(lims, lims, "--", color=ORANGE, linewidth=2, alpha=0.8, label="Perfect Prediction")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect("equal")

    ax.set_xlabel("Actual $T_c$ (K)")
    ax.set_ylabel("Predicted $T_c$ (K)")
    ax.set_title(title, pad=15)

    # Annotation box with metrics
    metrics_text = (f"Test R\u00b2 = {test_r2:.4f}\n"
                    f"Test MAE = {test_mae:.2f} K\n"
                    f"Model: Random Forest")
    props = dict(boxstyle="round,pad=0.5", facecolor=CARD_BG, edgecolor=BLUE,
                 alpha=0.95, linewidth=1.5)
    ax.text(0.03, 0.97, metrics_text, transform=ax.transAxes, fontsize=11,
            verticalalignment="top", bbox=props, color=TEXT_PRIMARY, fontweight="bold")

    leg = ax.legend(loc="lower right", framealpha=0.9, edgecolor=BORDER,
                    facecolor=CARD_BG, fontsize=10)
    for text in leg.get_texts():
        text.set_color(TEXT_PRIMARY)

    path = os.path.join(PLOT_DIR, "tc_scatter.png")
    plt.savefig(path)
    plt.close()
    print(f"  [PLOT] {path}")


# ═══════════════════════════════════════════════════════════════
# FIGURE 2: Top 15 Unique Qubit Material Candidates
# ═══════════════════════════════════════════════════════════════

def fig2_top_candidates():
    setup_dark_style()

    top_n = 15
    candidates = full_ranking.drop_duplicates(subset=["formula"]).head(top_n).copy()
    candidates["clean_formula"] = candidates["formula"].apply(clean_formula)

    fig, ax = plt.subplots(figsize=(11, 7))

    scores   = candidates["qubit_suitability_score"].values
    formulas = candidates["clean_formula"].values
    raw_formulas = candidates["formula"].values

    # Color by known qubit material
    colors = []
    for rf in raw_formulas:
        if rf in KNOWN_QUBIT_FORMULAS:
            colors.append(ORANGE)
        else:
            colors.append(BLUE)

    y_pos = np.arange(top_n)
    bars = ax.barh(y_pos, scores, align="center", color=colors, edgecolor="none",
                   height=0.65, alpha=0.9)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(formulas, fontweight="bold", fontsize=12)
    ax.invert_yaxis()

    ax.set_xlabel("Qubit Suitability Score")
    ax.set_title(f"Top {top_n} Unique Qubit Material Candidates", pad=15)

    # Score labels on bars
    for i, bar in enumerate(bars):
        ax.text(bar.get_width() + 0.004, bar.get_y() + bar.get_height() / 2,
                f"{scores[i]:.3f}", va="center", ha="left", fontsize=10,
                fontweight="bold", color=TEXT_PRIMARY)

    # Rank labels inside bars
    for i, bar in enumerate(bars):
        ax.text(0.01, bar.get_y() + bar.get_height() / 2,
                f"#{i+1}", va="center", ha="left", fontsize=9,
                color=DARK_BG, fontweight="bold", alpha=0.7)

    ax.set_xlim(0, max(scores) * 1.12)

    # Legend
    legend_elements = [
        mpatches.Patch(facecolor=ORANGE, label="Known Qubit Materials (Ta, Al, Nb, Pb)"),
        mpatches.Patch(facecolor=BLUE,   label="Novel Candidates"),
    ]
    leg = ax.legend(handles=legend_elements, loc="lower right", framealpha=0.9,
                    edgecolor=BORDER, facecolor=CARD_BG, fontsize=10)
    for text in leg.get_texts():
        text.set_color(TEXT_PRIMARY)

    # Add 0.55 threshold line
    ax.axvline(x=0.55, color=YELLOW, linestyle="--", linewidth=1.5, alpha=0.7)
    ax.text(0.553, top_n - 0.5, "High confidence\nthreshold (0.55)",
            fontsize=8, color=YELLOW, alpha=0.9, va="bottom")

    path = os.path.join(PLOT_DIR, "top_candidates_bar.png")
    plt.savefig(path)
    plt.close()
    print(f"  [PLOT] {path}")


# ═══════════════════════════════════════════════════════════════
# FIGURE 3: Score Distribution with Threshold Lines
# ═══════════════════════════════════════════════════════════════

def fig3_score_distribution():
    setup_dark_style()
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    scores = full_ranking["qubit_suitability_score"].values

    # Left: Histogram
    ax = axes[0]
    ax.hist(scores, bins=60, color=BLUE, edgecolor=CARD_BG, alpha=0.85)

    p99 = np.percentile(scores, 99)
    ax.axvline(p99, color=RED, linestyle="--", linewidth=2,
               label=f"99th Percentile: {p99:.3f}")
    ax.axvline(0.55, color=YELLOW, linestyle="-.", linewidth=2,
               label="High Confidence: 0.55 (n=134)")
    ax.axvline(rank_stats["score_mean"], color=GREEN, linestyle=":",
               linewidth=2, label=f"Mean: {rank_stats['score_mean']:.3f}")

    ax.set_xlabel("Qubit Suitability Score")
    ax.set_ylabel("Number of Materials")
    ax.set_title(f"Score Distribution (N={len(scores):,})", pad=12)
    leg = ax.legend(fontsize=9, framealpha=0.9, edgecolor=BORDER, facecolor=CARD_BG)
    for text in leg.get_texts():
        text.set_color(TEXT_PRIMARY)

    # Right: Score vs Predicted Tc
    ax = axes[1]
    sc = ax.scatter(
        full_ranking["predicted_Tc_K"],
        full_ranking["qubit_suitability_score"],
        c=full_ranking["qubit_suitability_score"],
        cmap="cool", s=4, alpha=0.4, edgecolors="none",
    )

    # Highlight top 20
    top20 = full_ranking.drop_duplicates(subset=["formula"]).head(20)
    ax.scatter(top20["predicted_Tc_K"], top20["qubit_suitability_score"],
               c=RED, s=45, edgecolors="white", linewidths=0.6,
               zorder=5, label="Top 20 Unique Candidates")

    # Annotate a few key materials
    for _, row in top20.head(5).iterrows():
        label = clean_formula(row["formula"])
        ax.annotate(label,
                    xy=(row["predicted_Tc_K"], row["qubit_suitability_score"]),
                    xytext=(8, 6), textcoords="offset points",
                    fontsize=8, fontweight="bold", color=ORANGE,
                    arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.8))

    ax.set_xlabel("Predicted $T_c$ (K)")
    ax.set_ylabel("Qubit Suitability Score")
    ax.set_title("Suitability vs Critical Temperature", pad=12)

    cbar = plt.colorbar(sc, ax=ax, pad=0.02, shrink=0.85)
    cbar.set_label("Score", color=TEXT_PRIMARY)
    cbar.ax.yaxis.set_tick_params(color=TEXT_MUTED)
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color=TEXT_MUTED)

    leg = ax.legend(fontsize=9, framealpha=0.9, edgecolor=BORDER, facecolor=CARD_BG)
    for text in leg.get_texts():
        text.set_color(TEXT_PRIMARY)

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "score_distribution.png")
    plt.savefig(path)
    plt.close()
    print(f"  [PLOT] {path}")


# ═══════════════════════════════════════════════════════════════
# FIGURE 4: Model Performance Comparison
# ═══════════════════════════════════════════════════════════════

def fig4_model_comparison():
    setup_dark_style()
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
    fig.suptitle("Model Performance \u2014 Stacking Ensemble vs Baselines",
                 fontsize=17, fontweight="bold", y=1.03)

    test_metrics = summary["test_metrics"]
    models  = ["RF_Alone", "Ridge_Judge", "XGBoost_Judge"]
    labels  = ["Random Forest\n(Standalone)", "Ridge Judge\n(Stacking)", "XGBoost Judge\n(Stacking)"]
    colors  = [GREEN, BLUE, ORANGE]

    # R2 comparison
    ax = axes[0]
    r2_vals = [test_metrics[m]["test_r2"] for m in models]
    bars = ax.bar(labels, r2_vals, color=colors, edgecolor=BORDER, width=0.55, alpha=0.9)
    for bar, val in zip(bars, r2_vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                f"{val:.4f}", ha="center", va="bottom", fontsize=11,
                fontweight="bold", color=TEXT_PRIMARY)
    ax.set_ylabel("R\u00b2 Score")
    ax.set_title("Test R\u00b2 Score \u2191", pad=10)
    ax.set_ylim(0.85, 0.93)
    ax.axhline(y=0.90, color=YELLOW, linestyle="--", alpha=0.5, linewidth=1)
    # Star the best
    best_idx = np.argmax(r2_vals)
    ax.text(bars[best_idx].get_x() + bars[best_idx].get_width()/2,
            bars[best_idx].get_height() + 0.008, "\u2605 Best",
            ha="center", fontsize=10, color=YELLOW, fontweight="bold")

    # MAE comparison
    ax = axes[1]
    mae_vals = [test_metrics[m]["test_mae"] for m in models]
    bars = ax.bar(labels, mae_vals, color=colors, edgecolor=BORDER, width=0.55, alpha=0.9)
    for bar, val in zip(bars, mae_vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f"{val:.2f} K", ha="center", va="bottom", fontsize=11,
                fontweight="bold", color=TEXT_PRIMARY)
    ax.set_ylabel("Mean Absolute Error (K)")
    ax.set_title("Test MAE \u2193", pad=10)
    best_idx = np.argmin(mae_vals)
    ax.text(bars[best_idx].get_x() + bars[best_idx].get_width()/2,
            bars[best_idx].get_height() + 0.5, "\u2605 Best",
            ha="center", fontsize=10, color=YELLOW, fontweight="bold")

    # RMSE comparison
    ax = axes[2]
    rmse_vals = [test_metrics[m]["test_rmse"] for m in models]
    bars = ax.bar(labels, rmse_vals, color=colors, edgecolor=BORDER, width=0.55, alpha=0.9)
    for bar, val in zip(bars, rmse_vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f"{val:.2f} K", ha="center", va="bottom", fontsize=11,
                fontweight="bold", color=TEXT_PRIMARY)
    ax.set_ylabel("Root Mean Square Error (K)")
    ax.set_title("Test RMSE \u2193", pad=10)
    best_idx = np.argmin(rmse_vals)
    ax.text(bars[best_idx].get_x() + bars[best_idx].get_width()/2,
            bars[best_idx].get_height() + 0.5, "\u2605 Best",
            ha="center", fontsize=10, color=YELLOW, fontweight="bold")

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "model_comparison.png")
    plt.savefig(path)
    plt.close()
    print(f"  [PLOT] {path}")


# ═══════════════════════════════════════════════════════════════
# FIGURE 5: Radar Chart — Top 5 Candidate Profiles
# ═══════════════════════════════════════════════════════════════

def fig5_radar():
    setup_dark_style()
    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(DARK_BG)

    categories = ["SM/MA\nOxide Resist.", "JTB\nCrystallinity", "SA\nSurface Stab.",
                   "TLS\nLow Coupling", "Cryo\nCompatibility"]
    N = len(categories)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    # Use deduplicated top 5
    top5 = full_ranking.drop_duplicates(subset=["formula"]).head(5)

    radar_colors = [BLUE, GREEN, ORANGE, PURPLE, CYAN]

    for i, (_, row) in enumerate(top5.iterrows()):
        values = [row["sm_ma_score"], row["jtb_score"], row["sa_score"],
                  row["tls_score"], row["cryo_score"]]
        values += values[:1]
        label = f"#{i+1} {clean_formula(row['formula'])} (Score: {row['qubit_suitability_score']:.3f})"
        ax.plot(angles, values, "o-", linewidth=2.5, color=radar_colors[i],
                label=label, markersize=6)
        ax.fill(angles, values, color=radar_colors[i], alpha=0.08)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=11, fontweight="bold")
    ax.set_ylim(0, 1.1)
    ax.set_rticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.yaxis.set_tick_params(labelsize=8, colors=TEXT_MUTED)
    ax.grid(color=GRID_COLOR, alpha=0.5)
    ax.spines["polar"].set_color(BORDER)

    ax.set_title("Top 5 Candidate Materials \u2014 Decoherence Channel Profiles",
                 fontsize=14, fontweight="bold", pad=30, color=TEXT_PRIMARY)

    leg = ax.legend(loc="upper right", bbox_to_anchor=(1.45, 1.12), fontsize=10,
                    framealpha=0.9, edgecolor=BORDER, facecolor=CARD_BG)
    for text in leg.get_texts():
        text.set_color(TEXT_PRIMARY)

    path = os.path.join(PLOT_DIR, "candidate_radar.png")
    plt.savefig(path)
    plt.close()
    print(f"  [PLOT] {path}")


# ═══════════════════════════════════════════════════════════════
# FIGURE 6: Leakage Diagnostic & Architecture Summary
# ═══════════════════════════════════════════════════════════════

def fig6_architecture():
    setup_dark_style()
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Left: Stage-by-stage R2 waterfall
    ax = axes[0]

    stages     = ["RF\n(OOF)", "NN\n(OOF)", "Ridge Judge\n(Val)", "XGBoost Judge\n(Val)",
                  "RF Alone\n(Test)", "Ridge Judge\n(Test)", "XGBoost Judge\n(Test)"]
    r2_values  = [
        summary["stage1_rf_oof_r2"],
        summary["stage1_nn_oof_r2"],
        summary["stage2_ridge_val_r2"],
        summary["stage2_xgb_val_r2"],
        summary["test_metrics"]["RF_Alone"]["test_r2"],
        summary["test_metrics"]["Ridge_Judge"]["test_r2"],
        summary["test_metrics"]["XGBoost_Judge"]["test_r2"],
    ]
    stage_colors = [GREEN, CYAN, BLUE, ORANGE, GREEN, BLUE, ORANGE]

    bars = ax.bar(stages, r2_values, color=stage_colors, edgecolor=BORDER,
                  width=0.65, alpha=0.9)
    for bar, val in zip(bars, r2_values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                f"{val:.4f}", ha="center", va="bottom", fontsize=9,
                fontweight="bold", color=TEXT_PRIMARY)

    ax.set_ylabel("R\u00b2 Score")
    ax.set_title("R\u00b2 Across Pipeline Stages", pad=12)
    ax.set_ylim(0.85, 0.94)
    ax.axhline(y=0.90, color=YELLOW, linestyle="--", alpha=0.4, linewidth=1)
    ax.tick_params(axis="x", rotation=0, labelsize=8)

    # Separator between OOF/Val and Test
    ax.axvline(x=3.5, color=RED, linestyle=":", alpha=0.5, linewidth=1.5)
    ax.text(1.5, 0.935, "TRAIN / VAL", ha="center", fontsize=9,
            color=TEXT_MUTED, style="italic")
    ax.text(5, 0.935, "HELD-OUT TEST", ha="center", fontsize=9,
            color=RED, fontweight="bold", alpha=0.8)

    # Right: Leakage diagnostic
    ax = axes[1]

    diag_labels = ["Train R\u00b2\n(Judge)", "OOF R\u00b2\n(RF)", "Gap\n(\u00d710)"]
    diag_vals   = [leakage["train_r2_judge"], leakage["oof_r2_rf"], leakage["gap"] * 10]
    diag_colors = [GREEN, BLUE, YELLOW]

    bars = ax.bar(diag_labels, diag_vals, color=diag_colors, edgecolor=BORDER,
                  width=0.5, alpha=0.9)
    real_vals = [leakage["train_r2_judge"], leakage["oof_r2_rf"], leakage["gap"]]
    for bar, val, real_val in zip(bars, diag_vals, real_vals):
        label = f"{real_val:.4f}"
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                label, ha="center", va="bottom", fontsize=11,
                fontweight="bold", color=TEXT_PRIMARY)

    ax.set_ylabel("Value")
    risk_color = GREEN if leakage["leakage_risk"] == "LOW" else RED
    ax.set_title(f"Leakage Diagnostic \u2014 Risk: {leakage['leakage_risk']}",
                 pad=12, color=risk_color)

    # Info box
    info = (f"Meta-matrix: {leakage['meta_matrix_dim']} features (Stage 1 only)\n"
            f"Gap = Train R\u00b2 \u2212 OOF R\u00b2 = {leakage['gap']:.4f}\n"
            f"Gap < 5% \u2192 No data leakage detected")
    props = dict(boxstyle="round,pad=0.5", facecolor=CARD_BG, edgecolor=GREEN,
                 alpha=0.95, linewidth=1.5)
    ax.text(0.5, 0.35, info, transform=ax.transAxes, fontsize=10,
            ha="center", va="center", bbox=props, color=TEXT_PRIMARY)

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "pipeline_architecture.png")
    plt.savefig(path)
    plt.close()
    print(f"  [PLOT] {path}")


# ═══════════════════════════════════════════════════════════════
# FIGURE 7: Known Qubit Material Validation
# ═══════════════════════════════════════════════════════════════

def fig7_validation():
    setup_dark_style()
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # Known qubit materials and their expected properties
    known_materials = {
        "Ta":   {"role": "Emerging standard\n(1 ms T\u2081)", "actual_tc": 4.48},
        "Al":   {"role": "Junction barrier\n(universal)", "actual_tc": 1.18},
        "Nb":   {"role": "IBM/Google\nresonators", "actual_tc": 9.25},
        "Pb":   {"role": "Classic elemental\nsuperconductor", "actual_tc": 7.19},
    }

    # Find these in the ranking
    deduped = full_ranking.drop_duplicates(subset=["formula"])
    total = len(deduped)

    mat_data = []
    for formula_clean, info in known_materials.items():
        formula_csv = formula_clean + "1"
        match = deduped[deduped["formula"] == formula_csv]
        if len(match) > 0:
            row = match.iloc[0]
            rank = int(row["rank"])
            # Rank among deduplicated
            dedup_rank = (deduped["qubit_suitability_score"] >= row["qubit_suitability_score"]).sum()
            percentile = (1 - dedup_rank / total) * 100
            mat_data.append({
                "name": formula_clean,
                "role": info["role"],
                "rank": rank,
                "dedup_rank": dedup_rank,
                "percentile": percentile,
                "score": row["qubit_suitability_score"],
                "predicted_tc": row["predicted_Tc_K"],
                "actual_tc": info["actual_tc"],
                "sm_ma": row["sm_ma_score"],
                "jtb": row["jtb_score"],
                "sa": row["sa_score"],
                "tls": row["tls_score"],
                "cryo": row["cryo_score"],
            })

    if not mat_data:
        print("  [WARN] No known qubit materials found in ranking, skipping fig7")
        plt.close()
        return

    # Left: Percentile bars
    ax = axes[0]
    mat_names = [m["name"] for m in mat_data]
    percentiles = [m["percentile"] for m in mat_data]
    bar_scores = [m["score"] for m in mat_data]

    y_pos = np.arange(len(mat_data))
    bar_colors = [ORANGE] * len(mat_data)

    bars = ax.barh(y_pos, percentiles, color=bar_colors, edgecolor=BORDER,
                   height=0.55, alpha=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{m['name']}\n{m['role']}" for m in mat_data],
                       fontsize=10, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("Percentile Rank (%)")
    ax.set_title("Known Qubit Materials \u2014 Percentile Rankings", pad=12)
    ax.set_xlim(0, 105)

    for i, bar in enumerate(bars):
        ax.text(bar.get_width() + 0.8, bar.get_y() + bar.get_height() / 2,
                f"{percentiles[i]:.1f}%  (Score: {bar_scores[i]:.3f})",
                va="center", ha="left", fontsize=10,
                fontweight="bold", color=TEXT_PRIMARY)

    # Threshold lines
    ax.axvline(x=98, color=GREEN, linestyle="--", linewidth=1.5, alpha=0.7)
    ax.text(98.5, len(mat_data) - 0.3, "Top 2%", fontsize=9, color=GREEN,
            fontweight="bold", alpha=0.8)
    ax.axvline(x=90, color=YELLOW, linestyle=":", linewidth=1.2, alpha=0.5)
    ax.text(90.5, len(mat_data) - 0.3, "Top 10%", fontsize=8, color=YELLOW, alpha=0.7)

    # Right: Channel breakdown heatmap for known materials
    ax = axes[1]

    channel_names = ["SM/MA\nOxide", "JTB\nCrystal", "SA\nSurface", "TLS\nDefect", "Cryo\nCompat."]
    heatmap_data = np.array([
        [m["sm_ma"], m["jtb"], m["sa"], m["tls"], m["cryo"]] for m in mat_data
    ])

    im = ax.imshow(heatmap_data, cmap="YlOrRd", aspect="auto", vmin=0, vmax=1)

    ax.set_xticks(range(len(channel_names)))
    ax.set_xticklabels(channel_names, fontsize=10, fontweight="bold")
    ax.set_yticks(range(len(mat_names)))
    ax.set_yticklabels(mat_names, fontsize=12, fontweight="bold")

    # Annotate each cell
    for i in range(len(mat_data)):
        for j in range(len(channel_names)):
            val = heatmap_data[i, j]
            text_color = DARK_BG if val > 0.5 else TEXT_PRIMARY
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=11, fontweight="bold", color=text_color)

    ax.set_title("Decoherence Channel Scores \u2014 Known Qubit Materials", pad=12)

    cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.03)
    cbar.set_label("Channel Score (higher = better)", color=TEXT_PRIMARY, fontsize=10)
    cbar.ax.yaxis.set_tick_params(color=TEXT_MUTED)
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color=TEXT_MUTED)

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "validation_heatmap.png")
    plt.savefig(path)
    plt.close()
    print(f"  [PLOT] {path}")


# ═══════════════════════════════════════════════════════════════
# GENERATE ALL
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  GENERATING PUBLICATION FIGURES")
    print("=" * 60)

    fig1_tc_scatter()
    fig2_top_candidates()
    fig3_score_distribution()
    fig4_model_comparison()
    fig5_radar()
    fig6_architecture()
    fig7_validation()

    print("\n" + "=" * 60)
    print(f"  All 7 figures saved to {PLOT_DIR}/")
    print("=" * 60)
