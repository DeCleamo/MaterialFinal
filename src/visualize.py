"""
Visualization Module
====================
Publication-quality plots for IEEE/APS paper format.
Uses matplotlib with paper-ready styling.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from matplotlib.patches import FancyBboxPatch
import json


# ═══════════════════════════════════════════════════════════════
# PAPER STYLE CONFIGURATION
# ═══════════════════════════════════════════════════════════════

def setup_paper_style():
    """Configure matplotlib for publication-quality figures."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

COLORS = {
    "RandomForest": "#2196F3",
    "XGBoost": "#FF6B35",
    "NeuralNetwork": "#7B2FBE",
    "accent": "#00BFA5",
    "bg": "#FAFAFA",
    "grid": "#E0E0E0",
}

CHANNEL_COLORS = {
    "SM (45%)": "#E53935",
    "JTB (30%)": "#FB8C00",
    "SA (15%)": "#43A047",
    "MA (10%)": "#1E88E5",
}


def plot_model_comparison(results, eval_data, output_dir="results/plots"):
    """Bar chart comparing all three models across metrics."""
    setup_paper_style()
    os.makedirs(output_dir, exist_ok=True)
    
    models = list(eval_data["test_metrics"].keys())
    metrics = ["test_r2", "test_mae", "test_rmse"]
    labels = ["R² Score", "MAE (K)", "RMSE (K)"]
    
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    
    for idx, (metric, label) in enumerate(zip(metrics, labels)):
        ax = axes[idx]
        values = [eval_data["test_metrics"][m][metric] for m in models]
        bars = ax.bar(models, values, color=[COLORS[m] for m in models],
                     edgecolor="white", linewidth=1.5, width=0.6)
        
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01*max(values),
                    f"{val:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
        
        ax.set_ylabel(label)
        ax.set_title(label, fontweight="bold")
        ax.set_xticklabels(models, rotation=15, ha="right")
    
    fig.suptitle("Model Performance Comparison on Test Set", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig1_model_comparison.png"))
    plt.close()
    print("  [PLOT] fig1_model_comparison.png")


def plot_predictions_scatter(eval_data, output_dir="results/plots"):
    """Scatter plot: predicted vs actual Tc for all models."""
    setup_paper_style()
    os.makedirs(output_dir, exist_ok=True)
    
    actual = eval_data["actual"]
    models = list(eval_data["predictions"].keys())
    
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    
    for idx, name in enumerate(models):
        ax = axes[idx]
        pred = eval_data["predictions"][name]
        r2 = eval_data["test_metrics"][name]["test_r2"]
        
        ax.scatter(actual, pred, alpha=0.3, s=8, color=COLORS[name], edgecolors="none")
        
        # Perfect prediction line
        lims = [min(actual.min(), pred.min()), max(actual.max(), pred.max())]
        ax.plot(lims, lims, "--", color="#333", linewidth=1, alpha=0.7, label="Perfect")
        
        ax.set_xlabel("Actual Tc (K)")
        ax.set_ylabel("Predicted Tc (K)")
        ax.set_title(f"{name}\nR² = {r2:.4f}", fontweight="bold")
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect("equal")
        ax.legend(loc="upper left", framealpha=0.9)
    
    fig.suptitle("Predicted vs Actual Critical Temperature", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig2_prediction_scatter.png"))
    plt.close()
    print("  [PLOT] fig2_prediction_scatter.png")


def plot_feature_importance(explain_results, output_dir="results/plots", top_n=15):
    """Horizontal bar chart of top features per model."""
    setup_paper_style()
    os.makedirs(output_dir, exist_ok=True)
    
    importance_data = explain_results["feature_importance"]
    models = list(importance_data.keys())
    
    fig, axes = plt.subplots(1, len(models), figsize=(5*len(models), 6))
    if len(models) == 1:
        axes = [axes]
    
    for idx, name in enumerate(models):
        ax = axes[idx]
        imp = importance_data[name]
        features = imp["features"][:top_n][::-1]
        values = imp["importances"][:top_n][::-1]
        
        # Color by engineered vs original
        colors = []
        for f in features:
            if any(tag in f for tag in ["oxide", "crystal", "diel", "surf", "cryo", "coherence"]):
                colors.append("#FF6B35")  # Engineered
            else:
                colors.append("#2196F3")  # Original
        
        ax.barh(range(len(features)), values, color=colors, edgecolor="white", height=0.7)
        ax.set_yticks(range(len(features)))
        ax.set_yticklabels([f[:30] for f in features], fontsize=8)
        ax.set_xlabel("Importance")
        ax.set_title(name, fontweight="bold")
    
    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#2196F3", label="Original UCI Feature"),
        Patch(facecolor="#FF6B35", label="Engineered Physics Feature"),
    ]
    fig.legend(handles=legend_elements, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
    
    fig.suptitle("Top Feature Importances by Model", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig3_feature_importance.png"))
    plt.close()
    print("  [PLOT] fig3_feature_importance.png")


def plot_loss_channel_breakdown(explain_results, output_dir="results/plots"):
    """Pie/donut chart showing loss channel contributions."""
    setup_paper_style()
    os.makedirs(output_dir, exist_ok=True)
    
    channel_imp = explain_results.get("channel_importance", {})
    if not channel_imp:
        return
    
    # Use best model's channel importance
    best_model = list(channel_imp.keys())[0]
    channels = channel_imp[best_model]
    
    # Group into the 4 main channels
    grouped = {
        "SM Interface (45%)": channels.get("SM_45pct", 0),
        "JTB Barrier (30%)": channels.get("JTB_30pct", 0),
        "SA Interface (15%)": channels.get("SA_15pct", 0),
        "TLS Coupling": channels.get("TLS_coupling", 0),
        "Cryogenic": channels.get("cryogenic", 0),
        "Base Properties": channels.get("base_material_properties", 0),
    }
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    labels = list(grouped.keys())
    sizes = list(grouped.values())
    colors = ["#E53935", "#FB8C00", "#43A047", "#1E88E5", "#7B2FBE", "#78909C"]
    
    wedges, texts, autotexts = ax.pie(
        sizes, labels=labels, colors=colors, autopct="%1.1f%%",
        startangle=90, pctdistance=0.85,
        wedgeprops=dict(width=0.4, edgecolor="white", linewidth=2),
    )
    
    for t in autotexts:
        t.set_fontsize(9)
        t.set_fontweight("bold")
    
    ax.set_title(f"Feature Importance by Decoherence Channel\n({best_model})",
                fontsize=12, fontweight="bold")
    
    plt.savefig(os.path.join(output_dir, "fig4_channel_breakdown.png"))
    plt.close()
    print("  [PLOT] fig4_channel_breakdown.png")


def plot_top_candidates_radar(ranking, output_dir="results/plots", top_n=5):
    """Radar chart for top candidate materials."""
    setup_paper_style()
    os.makedirs(output_dir, exist_ok=True)
    
    score_cols = [c for c in ranking.columns if c.endswith("_score") and c != "qubit_suitability_score"]
    if not score_cols:
        return
    
    top = ranking.head(top_n)
    
    # Radar chart
    n_vars = len(score_cols)
    angles = np.linspace(0, 2 * np.pi, n_vars, endpoint=False).tolist()
    angles += angles[:1]
    
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    
    radar_colors = ["#2196F3", "#FF6B35", "#7B2FBE", "#00BFA5", "#E53935"]
    
    for idx, (_, row) in enumerate(top.iterrows()):
        values = [float(row[c]) for c in score_cols]
        values += values[:1]
        ax.plot(angles, values, "o-", color=radar_colors[idx % len(radar_colors)],
                linewidth=2, label=f"Rank #{int(row['rank'])} (Tc={row['predicted_Tc_K']:.0f}K)")
        ax.fill(angles, values, alpha=0.1, color=radar_colors[idx % len(radar_colors)])
    
    ax.set_xticks(angles[:-1])
    labels = [c.replace("_score", "").replace("_", " ").title() for c in score_cols]
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=8)
    ax.set_title("Top Candidate Materials — Multi-Axis Profile", fontsize=12,
                fontweight="bold", pad=20)
    
    plt.savefig(os.path.join(output_dir, "fig5_candidate_radar.png"))
    plt.close()
    print("  [PLOT] fig5_candidate_radar.png")


def plot_score_distribution(ranking, output_dir="results/plots"):
    """Distribution of qubit suitability scores across all materials."""
    setup_paper_style()
    os.makedirs(output_dir, exist_ok=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Histogram
    ax = axes[0]
    scores = ranking["qubit_suitability_score"].values
    ax.hist(scores, bins=50, color="#2196F3", edgecolor="white", alpha=0.8)
    ax.axvline(np.percentile(scores, 95), color="#E53935", linestyle="--",
              linewidth=2, label=f"95th percentile = {np.percentile(scores, 95):.3f}")
    ax.set_xlabel("Qubit Suitability Score")
    ax.set_ylabel("Count")
    ax.set_title("Score Distribution", fontweight="bold")
    ax.legend()
    
    # Score vs Tc
    ax = axes[1]
    ax.scatter(ranking["predicted_Tc_K"], ranking["qubit_suitability_score"],
              alpha=0.3, s=8, color="#7B2FBE", edgecolors="none")
    
    # Highlight top 50
    top50 = ranking.head(50)
    ax.scatter(top50["predicted_Tc_K"], top50["qubit_suitability_score"],
              s=30, color="#FF6B35", edgecolors="black", linewidth=0.5,
              label="Top 50 Candidates", zorder=5)
    
    ax.set_xlabel("Predicted Tc (K)")
    ax.set_ylabel("Qubit Suitability Score")
    ax.set_title("Suitability vs Critical Temperature", fontweight="bold")
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig6_score_distribution.png"))
    plt.close()
    print("  [PLOT] fig6_score_distribution.png")


def plot_training_curves(results, output_dir="results/plots"):
    """Training loss curves for the neural network."""
    setup_paper_style()
    os.makedirs(output_dir, exist_ok=True)
    
    nn_result = results.get("NeuralNetwork")
    if nn_result is None:
        return
    
    model = nn_result["model"]
    history = model.history
    
    fig, ax = plt.subplots(figsize=(8, 5))
    
    epochs = range(1, len(history["train_loss"]) + 1)
    ax.plot(epochs, history["train_loss"], color="#2196F3", linewidth=2, label="Train Loss")
    if history["val_loss"]:
        ax.plot(epochs, history["val_loss"], color="#FF6B35", linewidth=2, label="Validation Loss")
    
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.set_title("Neural Network Training Convergence", fontweight="bold")
    ax.legend()
    ax.set_yscale("log")
    
    plt.savefig(os.path.join(output_dir, "fig7_nn_training.png"))
    plt.close()
    print("  [PLOT] fig7_nn_training.png")


def plot_cv_comparison(results, output_dir="results/plots"):
    """Cross-validation results comparison with error bars."""
    setup_paper_style()
    os.makedirs(output_dir, exist_ok=True)
    
    models_with_cv = {k: v for k, v in results.items() if v.get("cv")}
    if not models_with_cv:
        return
    
    fig, ax = plt.subplots(figsize=(8, 5))
    
    names = list(models_with_cv.keys())
    means = [models_with_cv[n]["cv"]["r2_mean"] for n in names]
    stds = [models_with_cv[n]["cv"]["r2_std"] for n in names]
    
    bars = ax.bar(names, means, yerr=stds, capsize=8,
                 color=[COLORS[n] for n in names], edgecolor="white",
                 linewidth=1.5, width=0.5, error_kw={"linewidth": 2})
    
    for bar, mean, std in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + std + 0.005,
                f"{mean:.4f}±{std:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    
    ax.set_ylabel("R² Score")
    ax.set_title("5-Fold Cross-Validation R² Comparison", fontweight="bold")
    ax.set_ylim(bottom=max(0, min(means) - 0.1))
    
    plt.savefig(os.path.join(output_dir, "fig8_cv_comparison.png"))
    plt.close()
    print("  [PLOT] fig8_cv_comparison.png")


def generate_all_plots(results, eval_data, explain_results, ranking, output_dir="results/plots"):
    """Generate all publication figures."""
    print("\n" + "=" * 70)
    print("  GENERATING PUBLICATION FIGURES")
    print("=" * 70)
    
    os.makedirs(output_dir, exist_ok=True)
    
    plot_model_comparison(results, eval_data, output_dir)
    plot_predictions_scatter(eval_data, output_dir)
    plot_feature_importance(explain_results, output_dir)
    plot_loss_channel_breakdown(explain_results, output_dir)
    plot_top_candidates_radar(ranking, output_dir)
    plot_score_distribution(ranking, output_dir)
    plot_training_curves(results, output_dir)
    plot_cv_comparison(results, output_dir)
    
    print(f"\n[DONE] 8 figures saved to {output_dir}/")
    print("=" * 70)
