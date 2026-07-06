"""
Visualization Module — Version 2 (Research-Grade)
===================================================
15 publication-quality plots for IEEE/APS paper format.

Original (V1):
  Fig 1: Model Comparison Bar Chart
  Fig 2: Prediction Scatter Plot
  Fig 3: Feature Importance
  Fig 4: Channel Breakdown (Donut)
  Fig 5: Candidate Radar Chart
  Fig 6: Score Distribution
  Fig 7: NN Training Curve
  Fig 8: Cross-Validation Comparison

New (V2):
  Fig 9: Learning Curves
  Fig 10: Residual Analysis
  Fig 11: SHAP Beeswarm
  Fig 12: Partial Dependence Plots
  Fig 13: Stacking Ensemble Architecture Diagram
  Fig 14: Bootstrap Confidence Intervals
  Fig 15: Permutation vs Built-in Importance
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from matplotlib.patches import FancyBboxPatch, Patch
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
    "LightGBM": "#4CAF50",
    "CatBoost": "#9C27B0",
    "ExtraTrees": "#00BCD4",
    "NeuralNetwork": "#7B2FBE",
    "StackingEnsemble": "#E91E63",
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


# ═══════════════════════════════════════════════════════════════
# ORIGINAL V1 PLOTS (1-8)
# ═══════════════════════════════════════════════════════════════

def plot_model_comparison(results, eval_data, output_dir="results/plots"):
    """Fig 1: Bar chart comparing all models across metrics."""
    setup_paper_style()
    os.makedirs(output_dir, exist_ok=True)

    models = list(eval_data["test_metrics"].keys())
    metrics = ["test_r2", "test_mae", "test_rmse"]
    labels = ["R² Score", "MAE (K)", "RMSE (K)"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for idx, (metric, label) in enumerate(zip(metrics, labels)):
        ax = axes[idx]
        values = [eval_data["test_metrics"][m][metric] for m in models]
        colors = [COLORS.get(m, "#999999") for m in models]
        bars = ax.bar(range(len(models)), values, color=colors,
                     edgecolor="white", linewidth=1.5, width=0.6)

        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01*max(values),
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

        ax.set_ylabel(label)
        ax.set_title(label, fontweight="bold")
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([m[:12] for m in models], rotation=30, ha="right", fontsize=8)

    fig.suptitle("Model Performance Comparison on Test Set", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig1_model_comparison.png"))
    plt.close()
    print("  [PLOT] fig1_model_comparison.png")


def plot_predictions_scatter(eval_data, output_dir="results/plots"):
    """Fig 2: Scatter plot — predicted vs actual Tc for all models."""
    setup_paper_style()
    os.makedirs(output_dir, exist_ok=True)

    actual = eval_data["actual"]
    models = list(eval_data["predictions"].keys())
    n_models = len(models)
    n_cols = min(4, n_models)
    n_rows = (n_models + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.5*n_cols, 4.5*n_rows))
    if n_models == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for idx, name in enumerate(models):
        ax = axes[idx]
        pred = eval_data["predictions"][name]
        r2 = eval_data["test_metrics"][name]["test_r2"]
        rmse = eval_data["test_metrics"][name]["test_rmse"]

        ax.scatter(actual, pred, alpha=0.3, s=8,
                  color=COLORS.get(name, "#999"), edgecolors="none")

        # Perfect prediction line
        lims = [min(actual.min(), pred.min()), max(actual.max(), pred.max())]
        ax.plot(lims, lims, "--", color="#333", linewidth=1, alpha=0.7, label="Perfect")

        ax.set_xlabel("Actual Tc (K)")
        ax.set_ylabel("Predicted Tc (K)")
        ax.set_title(f"{name}\nR²={r2:.4f}  RMSE={rmse:.2f}K", fontweight="bold", fontsize=10)
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect("equal")
        ax.legend(loc="upper left", framealpha=0.9)

    # Hide unused axes
    for idx in range(n_models, len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle("Predicted vs Actual Critical Temperature", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig2_prediction_scatter.png"))
    plt.close()
    print("  [PLOT] fig2_prediction_scatter.png")


def plot_feature_importance(explain_results, output_dir="results/plots", top_n=15):
    """Fig 3: Horizontal bar chart of top features per model."""
    setup_paper_style()
    os.makedirs(output_dir, exist_ok=True)

    importance_data = explain_results["feature_importance"]
    # Show top 3 models only for readability
    model_names = list(importance_data.keys())[:4]

    fig, axes = plt.subplots(1, len(model_names), figsize=(5*len(model_names), 7))
    if len(model_names) == 1:
        axes = [axes]

    for idx, name in enumerate(model_names):
        ax = axes[idx]
        imp = importance_data[name]
        features = imp["features"][:top_n][::-1]
        values = imp["importances"][:top_n][::-1]

        # Color by feature type
        colors = []
        for f in features:
            if any(tag in f for tag in ["oxide", "crystal", "diel", "surf", "cryo", "coherence"]):
                colors.append("#FF6B35")  # V1 engineered
            elif any(tag in f for tag in ["bcs", "interact", "ratio_", "cv_squared",
                                          "range_ratio", "thermal_electronic", "packing"]):
                colors.append("#E91E63")  # V2 engineered
            else:
                colors.append("#2196F3")  # Original

        ax.barh(range(len(features)), values, color=colors, edgecolor="white", height=0.7)
        ax.set_yticks(range(len(features)))
        ax.set_yticklabels([f[:30] for f in features], fontsize=7)
        ax.set_xlabel("Importance")
        ax.set_title(name, fontweight="bold")

    # Legend
    legend_elements = [
        Patch(facecolor="#2196F3", label="Original UCI Feature"),
        Patch(facecolor="#FF6B35", label="V1 Physics Feature"),
        Patch(facecolor="#E91E63", label="V2 BCS/Interaction Feature"),
    ]
    fig.legend(handles=legend_elements, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))

    fig.suptitle("Top Feature Importances by Model", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig3_feature_importance.png"))
    plt.close()
    print("  [PLOT] fig3_feature_importance.png")


def plot_loss_channel_breakdown(explain_results, output_dir="results/plots"):
    """Fig 4: Donut chart showing loss channel contributions."""
    setup_paper_style()
    os.makedirs(output_dir, exist_ok=True)

    channel_imp = explain_results.get("channel_importance", {})
    if not channel_imp:
        return

    best_model = list(channel_imp.keys())[0]
    channels = channel_imp[best_model]

    grouped = {
        "SM Interface (45%)": channels.get("SM_45pct", 0),
        "JTB Barrier (30%)": channels.get("JTB_30pct", 0),
        "SA Interface (15%)": channels.get("SA_15pct", 0),
        "TLS Coupling": channels.get("TLS_coupling", 0),
        "Cryogenic": channels.get("cryogenic", 0),
        "BCS Theory": channels.get("BCS_theory", 0),
        "Interactions": channels.get("interactions", 0),
        "Statistics": channels.get("statistics", 0),
        "Base Properties": channels.get("base_material_properties", 0),
    }

    # Remove zero-value entries
    grouped = {k: v for k, v in grouped.items() if v > 0.001}

    fig, ax = plt.subplots(figsize=(9, 7))

    labels = list(grouped.keys())
    sizes = list(grouped.values())
    colors = ["#E53935", "#FB8C00", "#43A047", "#1E88E5", "#7B2FBE",
              "#E91E63", "#00BCD4", "#FFC107", "#78909C"][:len(labels)]

    wedges, texts, autotexts = ax.pie(
        sizes, labels=labels, colors=colors, autopct="%1.1f%%",
        startangle=90, pctdistance=0.85,
        wedgeprops=dict(width=0.4, edgecolor="white", linewidth=2),
    )

    for t in autotexts:
        t.set_fontsize(8)
        t.set_fontweight("bold")

    ax.set_title(f"Feature Importance by Decoherence Channel\n({best_model})",
                fontsize=12, fontweight="bold")

    plt.savefig(os.path.join(output_dir, "fig4_channel_breakdown.png"))
    plt.close()
    print("  [PLOT] fig4_channel_breakdown.png")


def plot_top_candidates_radar(ranking, output_dir="results/plots", top_n=5):
    """Fig 5: Radar chart for top candidate materials."""
    setup_paper_style()
    os.makedirs(output_dir, exist_ok=True)

    score_cols = [c for c in ranking.columns if c.endswith("_score") and c != "qubit_suitability_score"]
    if not score_cols:
        return

    top = ranking.head(top_n)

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
    """Fig 6: Distribution of qubit suitability scores."""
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
    """Fig 7: Neural Network training loss curves."""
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
    ax.set_ylabel("Huber Loss")
    ax.set_title("Neural Network Training Convergence (V2 — ResNet)", fontweight="bold")
    ax.legend()
    ax.set_yscale("log")

    plt.savefig(os.path.join(output_dir, "fig7_nn_training.png"))
    plt.close()
    print("  [PLOT] fig7_nn_training.png")


def plot_cv_comparison(results, output_dir="results/plots"):
    """Fig 8: Cross-validation results with error bars."""
    setup_paper_style()
    os.makedirs(output_dir, exist_ok=True)

    models_with_cv = {k: v for k, v in results.items() if v.get("cv") and "r2_mean" in (v["cv"] or {})}
    if not models_with_cv:
        return

    fig, ax = plt.subplots(figsize=(10, 5))

    names = list(models_with_cv.keys())
    means = [models_with_cv[n]["cv"]["r2_mean"] for n in names]
    stds = [models_with_cv[n]["cv"]["r2_std"] for n in names]

    bars = ax.bar(range(len(names)), means, yerr=stds, capsize=8,
                 color=[COLORS.get(n, "#999") for n in names], edgecolor="white",
                 linewidth=1.5, width=0.5, error_kw={"linewidth": 2})

    for bar, mean, std in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + std + 0.003,
                f"{mean:.4f}±{std:.4f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax.set_ylabel("R² Score")
    n_folds = models_with_cv[names[0]]["cv"].get("n_folds", 10)
    ax.set_title(f"{n_folds}-Fold Cross-Validation R² Comparison", fontweight="bold")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n[:12] for n in names], rotation=20, ha="right", fontsize=9)
    ax.set_ylim(bottom=max(0, min(means) - 0.1))

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig8_cv_comparison.png"))
    plt.close()
    print("  [PLOT] fig8_cv_comparison.png")


# ═══════════════════════════════════════════════════════════════
# NEW V2 PLOTS (9-15)
# ═══════════════════════════════════════════════════════════════

def plot_learning_curves(lc_results, output_dir="results/plots"):
    """Fig 9: Learning curves — performance vs training data size."""
    setup_paper_style()
    os.makedirs(output_dir, exist_ok=True)

    if not lc_results:
        return

    fig, ax = plt.subplots(figsize=(10, 6))

    for name, lc in lc_results.items():
        sizes = lc["train_sizes"]
        train_mean = np.array(lc["train_scores_mean"])
        train_std = np.array(lc["train_scores_std"])
        val_mean = np.array(lc["val_scores_mean"])
        val_std = np.array(lc["val_scores_std"])

        color = COLORS.get(name, "#999")

        ax.plot(sizes, train_mean, "-", color=color, alpha=0.4, label=f"{name} (train)")
        ax.fill_between(sizes, train_mean - train_std, train_mean + train_std,
                        alpha=0.1, color=color)

        ax.plot(sizes, val_mean, "--", color=color, linewidth=2, label=f"{name} (val)")
        ax.fill_between(sizes, val_mean - val_std, val_mean + val_std,
                        alpha=0.1, color=color)

    ax.set_xlabel("Training Set Size")
    ax.set_ylabel("R² Score")
    ax.set_title("Learning Curves — Performance vs Training Data Size", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_ylim(0.5, 1.05)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig9_learning_curves.png"))
    plt.close()
    print("  [PLOT] fig9_learning_curves.png")


def plot_residual_analysis(eval_data, output_dir="results/plots"):
    """Fig 10: Residual analysis — error distribution + QQ plot."""
    setup_paper_style()
    os.makedirs(output_dir, exist_ok=True)

    actual = eval_data["actual"]
    best_name = eval_data["best_model"]
    pred = eval_data["predictions"][best_name]
    residuals = actual - pred

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # (a) Residual histogram
    ax = axes[0, 0]
    ax.hist(residuals, bins=80, color="#2196F3", edgecolor="white", alpha=0.8, density=True)
    # Overlay normal distribution
    x = np.linspace(residuals.min(), residuals.max(), 200)
    from scipy.stats import norm
    ax.plot(x, norm.pdf(x, loc=np.mean(residuals), scale=np.std(residuals)),
            color="#E53935", linewidth=2, label="Normal fit")
    ax.set_xlabel("Residual (Actual - Predicted) [K]")
    ax.set_ylabel("Density")
    ax.set_title("(a) Residual Distribution", fontweight="bold")
    ax.legend()

    # (b) Residuals vs predicted
    ax = axes[0, 1]
    ax.scatter(pred, residuals, alpha=0.3, s=8, color="#7B2FBE", edgecolors="none")
    ax.axhline(0, color="#333", linewidth=1, linestyle="--")
    ax.set_xlabel("Predicted Tc (K)")
    ax.set_ylabel("Residual [K]")
    ax.set_title("(b) Residuals vs Predicted (Heteroscedasticity Check)", fontweight="bold")

    # (c) QQ plot
    ax = axes[1, 0]
    from scipy.stats import probplot
    probplot(residuals, dist="norm", plot=ax)
    ax.set_title("(c) Q-Q Plot (Normality Check)", fontweight="bold")

    # (d) Residuals vs actual Tc
    ax = axes[1, 1]
    ax.scatter(actual, np.abs(residuals), alpha=0.3, s=8, color="#FF6B35", edgecolors="none")
    ax.set_xlabel("Actual Tc (K)")
    ax.set_ylabel("|Residual| [K]")
    ax.set_title("(d) Absolute Error vs Actual Tc", fontweight="bold")

    # Add statistics text
    stats_text = (f"Mean: {np.mean(residuals):.2f} K\n"
                  f"Std: {np.std(residuals):.2f} K\n"
                  f"Skew: {float(pd.Series(residuals).skew()):.3f}\n"
                  f"Kurt: {float(pd.Series(residuals).kurtosis()):.3f}")
    axes[0, 0].text(0.98, 0.98, stats_text, transform=axes[0, 0].transAxes,
                    fontsize=8, verticalalignment="top", horizontalalignment="right",
                    bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    fig.suptitle(f"Residual Analysis — {best_name}", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig10_residual_analysis.png"))
    plt.close()
    print("  [PLOT] fig10_residual_analysis.png")


def plot_shap_beeswarm(explain_results, output_dir="results/plots"):
    """Fig 11: SHAP beeswarm plot for best tree model."""
    setup_paper_style()
    os.makedirs(output_dir, exist_ok=True)

    import shap

    shap_data = explain_results.get("shap_data", {})
    if not shap_data:
        return

    # Use XGBoost or best available
    for model_name in ["XGBoost", "LightGBM", "RandomForest", "CatBoost", "ExtraTrees"]:
        if model_name in shap_data:
            sv = shap_data[model_name]["shap_values"]
            x_shap = shap_data[model_name]["X_shap"]
            break
    else:
        return

    fig, ax = plt.subplots(figsize=(10, 8))
    shap.summary_plot(sv, x_shap, max_display=20, show=False)
    plt.title(f"SHAP Feature Impact — {model_name}", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig11_shap_beeswarm.png"))
    plt.close()
    print("  [PLOT] fig11_shap_beeswarm.png")


def plot_partial_dependence(explain_results, output_dir="results/plots"):
    """Fig 12: Partial Dependence Plots for top features."""
    setup_paper_style()
    os.makedirs(output_dir, exist_ok=True)

    pd_data = explain_results.get("partial_dependence_full", {})
    pd_features = {k: v for k, v in pd_data.items() if not k.startswith("_")}

    if not pd_features:
        return

    n_features = min(6, len(pd_features))
    n_cols = 3
    n_rows = (n_features + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
    axes = axes.flatten() if n_features > 1 else [axes]

    model_name = pd_data.get("_model_used", "Model")

    for idx, (feat_name, feat_data) in enumerate(list(pd_features.items())[:n_features]):
        ax = axes[idx]
        grid = feat_data["grid_values"]
        avg = feat_data["avg_predictions"]
        ax.plot(grid, avg, color="#2196F3", linewidth=2)
        ax.fill_between(grid, avg, alpha=0.1, color="#2196F3")
        ax.set_xlabel(feat_name[:30], fontsize=8)
        ax.set_ylabel("Partial Dependence")
        ax.set_title(feat_name[:25], fontweight="bold", fontsize=9)

    for idx in range(n_features, len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle(f"Partial Dependence Plots ({model_name})", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig12_partial_dependence.png"))
    plt.close()
    print("  [PLOT] fig12_partial_dependence.png")


def plot_stacking_architecture(results, output_dir="results/plots"):
    """Fig 13: Stacking ensemble architecture diagram."""
    setup_paper_style()
    os.makedirs(output_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10)
    ax.axis("off")

    # Title
    ax.text(7, 9.5, "Stacking Ensemble Architecture", fontsize=16, fontweight="bold",
            ha="center", va="center")

    # Input
    ax.add_patch(FancyBboxPatch((5.5, 8.2), 3, 0.8, boxstyle="round,pad=0.1",
                                facecolor="#E3F2FD", edgecolor="#1565C0", linewidth=2))
    ax.text(7, 8.6, "Input Features\n(81 + engineered)", ha="center", va="center", fontsize=9)

    # Base models (Level 0)
    base_models = ["RandomForest", "XGBoost", "LightGBM", "CatBoost", "ExtraTrees", "NeuralNet"]
    positions = np.linspace(1.2, 12.8, len(base_models))

    meta_weights = {}
    if "StackingEnsemble" in results:
        stack = results["StackingEnsemble"]["model"]
        if hasattr(stack, "meta_weights_"):
            meta_weights = stack.meta_weights_

    for i, (name, x_pos) in enumerate(zip(base_models, positions)):
        color = COLORS.get(name, COLORS.get("NeuralNetwork", "#999"))
        ax.add_patch(FancyBboxPatch((x_pos - 0.9, 5.0), 1.8, 1.5, boxstyle="round,pad=0.1",
                                    facecolor=color, edgecolor="white", linewidth=2, alpha=0.7))
        ax.text(x_pos, 6.0, name[:10], ha="center", va="center", fontsize=7,
                fontweight="bold", color="white")

        weight = meta_weights.get(name, meta_weights.get("NeuralNetwork", 0))
        if weight:
            ax.text(x_pos, 5.3, f"w={weight:.3f}", ha="center", va="center", fontsize=7, color="white")

        # Arrows from input to base models
        ax.annotate("", xy=(x_pos, 6.5), xytext=(7, 8.2),
                   arrowprops=dict(arrowstyle="->", color="#666", lw=1))

        # Arrows from base models to OOF
        ax.annotate("", xy=(x_pos, 3.5), xytext=(x_pos, 5.0),
                   arrowprops=dict(arrowstyle="->", color="#666", lw=1))

    # OOF predictions
    ax.add_patch(FancyBboxPatch((3.5, 2.7), 7, 0.8, boxstyle="round,pad=0.1",
                                facecolor="#FFF3E0", edgecolor="#E65100", linewidth=2))
    ax.text(7, 3.1, "Out-of-Fold (OOF) Predictions — K-Fold Cross-Validation",
            ha="center", va="center", fontsize=9)

    # Meta-learner
    ax.add_patch(FancyBboxPatch((5, 1.0), 4, 1.0, boxstyle="round,pad=0.1",
                                facecolor="#E91E63", edgecolor="white", linewidth=2, alpha=0.8))
    ax.text(7, 1.5, "Ridge Meta-Learner\n(Level 1)", ha="center", va="center",
            fontsize=10, fontweight="bold", color="white")

    ax.annotate("", xy=(7, 2.0), xytext=(7, 2.7),
               arrowprops=dict(arrowstyle="->", color="#333", lw=2))

    # Output
    ax.add_patch(FancyBboxPatch((5.5, -0.3), 3, 0.8, boxstyle="round,pad=0.1",
                                facecolor="#C8E6C9", edgecolor="#2E7D32", linewidth=2))
    ax.text(7, 0.1, "Final Tc Prediction", ha="center", va="center",
            fontsize=10, fontweight="bold")

    ax.annotate("", xy=(7, 0.5), xytext=(7, 1.0),
               arrowprops=dict(arrowstyle="->", color="#333", lw=2))

    # Labels
    ax.text(0.5, 5.75, "Level 0\n(Base Learners)", ha="center", va="center",
            fontsize=10, fontweight="bold", color="#333", rotation=90)
    ax.text(0.5, 1.5, "Level 1\n(Meta-Learner)", ha="center", va="center",
            fontsize=10, fontweight="bold", color="#333", rotation=90)

    plt.savefig(os.path.join(output_dir, "fig13_stacking_architecture.png"))
    plt.close()
    print("  [PLOT] fig13_stacking_architecture.png")


def plot_bootstrap_ci(ci_results, output_dir="results/plots"):
    """Fig 14: Bootstrap confidence interval comparison."""
    setup_paper_style()
    os.makedirs(output_dir, exist_ok=True)

    if not ci_results:
        return

    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    metrics = ["r2", "mae", "rmse"]
    titles = ["R² Score", "MAE (K)", "RMSE (K)"]

    for idx, (metric, title) in enumerate(zip(metrics, titles)):
        ax = axes[idx]
        models = list(ci_results.keys())
        positions = range(len(models))

        for i, name in enumerate(models):
            lo, mid, hi = ci_results[name][metric]
            color = COLORS.get(name, "#999")

            # Point and error bar
            ax.errorbar(i, mid, yerr=[[mid-lo], [hi-mid]],
                       fmt="o", color=color, markersize=8, capsize=8,
                       capthick=2, elinewidth=2)
            ax.text(i, hi + 0.005*(max(hi for _, (_, _, hi) in zip(models,
                    [ci_results[n][metric] for n in models])) - min(lo for _, (lo, _, _) in zip(models,
                    [ci_results[n][metric] for n in models]))),
                    f"{mid:.4f}", ha="center", va="bottom", fontsize=7, fontweight="bold")

        ax.set_xticks(positions)
        ax.set_xticklabels([n[:12] for n in models], rotation=30, ha="right", fontsize=8)
        ax.set_ylabel(title)
        ax.set_title(f"95% Bootstrap CI — {title}", fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig14_bootstrap_ci.png"))
    plt.close()
    print("  [PLOT] fig14_bootstrap_ci.png")


def plot_permutation_vs_builtin(explain_results, output_dir="results/plots"):
    """Fig 15: Permutation importance vs built-in importance comparison."""
    setup_paper_style()
    os.makedirs(output_dir, exist_ok=True)

    perm_data = explain_results.get("permutation_importance", {})
    feat_data = explain_results.get("feature_importance", {})

    if not perm_data:
        return

    # Use XGBoost or first available
    for model_name in ["XGBoost", "LightGBM", "RandomForest"]:
        if model_name in perm_data and model_name in feat_data:
            break
    else:
        return

    perm = perm_data[model_name]
    feat = feat_data[model_name]

    fig, axes = plt.subplots(1, 2, figsize=(14, 7))

    # Built-in importance
    ax = axes[0]
    features = feat["features"][:15][::-1]
    values = feat["importances"][:15][::-1]
    ax.barh(range(len(features)), values, color=COLORS.get(model_name, "#999"),
            edgecolor="white", height=0.7)
    ax.set_yticks(range(len(features)))
    ax.set_yticklabels([f[:28] for f in features], fontsize=7)
    ax.set_xlabel("Importance")
    ax.set_title(f"Built-in Feature Importance ({model_name})", fontweight="bold")

    # Permutation importance
    ax = axes[1]
    perm_features = perm["features"][:15][::-1]
    perm_values = perm["importances_mean"][:15][::-1]
    perm_stds = perm["importances_std"][:15][::-1]
    ax.barh(range(len(perm_features)), perm_values, xerr=perm_stds,
            color="#E91E63", edgecolor="white", height=0.7, capsize=3)
    ax.set_yticks(range(len(perm_features)))
    ax.set_yticklabels([f[:28] for f in perm_features], fontsize=7)
    ax.set_xlabel("R² Decrease")
    ax.set_title(f"Permutation Importance ({model_name})", fontweight="bold")

    fig.suptitle("Feature Importance: Built-in vs Permutation (Model-Agnostic)",
                fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig15_permutation_vs_builtin.png"))
    plt.close()
    print("  [PLOT] fig15_permutation_vs_builtin.png")


# ═══════════════════════════════════════════════════════════════
# MAIN ENTRY POINT
# ═══════════════════════════════════════════════════════════════

def generate_all_plots(results, eval_data, explain_results, ranking,
                       output_dir="results/plots",
                       ci_results=None, lc_results=None):
    """Generate all 15 publication figures."""
    print("\n" + "=" * 70)
    print("  GENERATING PUBLICATION FIGURES (V2 — 15 FIGURES)")
    print("=" * 70)

    os.makedirs(output_dir, exist_ok=True)

    # ─── V1 Figures (1-8) ─────────────────────────────────────
    plot_model_comparison(results, eval_data, output_dir)
    plot_predictions_scatter(eval_data, output_dir)
    plot_feature_importance(explain_results, output_dir)
    plot_loss_channel_breakdown(explain_results, output_dir)
    plot_top_candidates_radar(ranking, output_dir)
    plot_score_distribution(ranking, output_dir)
    plot_training_curves(results, output_dir)
    plot_cv_comparison(results, output_dir)

    # ─── V2 Figures (9-15) ────────────────────────────────────
    if lc_results:
        plot_learning_curves(lc_results, output_dir)

    plot_residual_analysis(eval_data, output_dir)
    plot_shap_beeswarm(explain_results, output_dir)
    plot_partial_dependence(explain_results, output_dir)
    plot_stacking_architecture(results, output_dir)

    if ci_results:
        plot_bootstrap_ci(ci_results, output_dir)

    plot_permutation_vs_builtin(explain_results, output_dir)

    print(f"\n[DONE] 15 figures saved to {output_dir}/")
    print("=" * 70)
