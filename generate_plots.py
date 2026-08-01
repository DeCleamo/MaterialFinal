"""
Generate publication-quality figures from the pipeline results.
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import matplotlib.patches as mpatches

# ── Style ──────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor": "#161b22",
    "axes.edgecolor": "#30363d",
    "axes.labelcolor": "#c9d1d9",
    "text.color": "#c9d1d9",
    "xtick.color": "#8b949e",
    "ytick.color": "#8b949e",
    "grid.color": "#21262d",
    "grid.alpha": 0.6,
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
})

ACCENT  = "#58a6ff"
GREEN   = "#3fb950"
ORANGE  = "#f0883e"
RED     = "#f85149"
PURPLE  = "#bc8cff"
CYAN    = "#39d2c0"
YELLOW  = "#e3b341"

OUTPUT_DIR = "results/plots"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Load data ──────────────────────────────────────────────────
with open("results/training_summary.json") as f:
    summary = json.load(f)
with open("results/test_evaluation.json") as f:
    evaluation = json.load(f)
with open("results/leakage_diagnostic.json") as f:
    leakage = json.load(f)
with open("results/rankings/ranking_stats.json") as f:
    rank_stats = json.load(f)
with open("dashboard/data/feature_importance.json") as f:
    feat_imp = json.load(f)

top50 = pd.read_csv("results/rankings/top50_candidates.csv")
full_ranking = pd.read_csv("results/rankings/full_ranking.csv")

print(f"Loaded {len(full_ranking)} materials from full ranking.")

# ═══════════════════════════════════════════════════════════════
# FIGURE 1: Model Performance Comparison
# ═══════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Model Performance Comparison", fontsize=18, fontweight="bold", y=1.02)

# R² scores
models = ["RF (Stage 1)", "NN (Stage 1)", "XGBoost Judge\n(Stage 3)", "Test\n(Final)"]
r2_vals = [
    summary["stage1_rf_oof_r2"],
    summary["stage1_nn_oof_r2"],
    summary["stage3_val_r2"],
    summary["test_r2"],
]
colors = [GREEN, CYAN, ACCENT, ORANGE]
bars = axes[0].bar(models, r2_vals, color=colors, edgecolor="#30363d", linewidth=0.8, width=0.6)
axes[0].set_title("R² Score by Stage")
axes[0].set_ylabel("R² Score")
axes[0].set_ylim(0.8, 1.0)
axes[0].axhline(y=0.92, color=RED, linestyle="--", alpha=0.7, label="SOTA Baseline (0.92)")
axes[0].legend(fontsize=9, loc="lower right")
for bar, val in zip(bars, r2_vals):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                 f"{val:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#c9d1d9")

# MAE & RMSE
stage3 = evaluation["stage3_val_metrics"]
labels = ["Train MAE", "Val MAE", "Test MAE", "Train RMSE", "Val RMSE", "Test RMSE"]
vals   = [stage3["train_mae"], stage3["val_mae"], summary["test_mae"],
          stage3["train_rmse"], stage3["val_rmse"], summary["test_rmse"]]
bar_colors = [GREEN, ACCENT, ORANGE] * 2
bars = axes[1].bar(labels, vals, color=bar_colors, edgecolor="#30363d", linewidth=0.8, width=0.6)
axes[1].set_title("Error Metrics (Kelvin)")
axes[1].set_ylabel("Error (K)")
axes[1].tick_params(axis='x', rotation=45)
for bar, val in zip(bars, vals):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                 f"{val:.1f}", ha="center", va="bottom", fontsize=8, color="#c9d1d9")

# Leakage diagnostic
leak_labels = ["Train R²", "Val R²", "Gap"]
leak_vals   = [leakage["direct_train_r2"], leakage["val_r2"], leakage["train_val_gap"]]
leak_colors = [GREEN, ACCENT, YELLOW]
bars = axes[2].bar(leak_labels, leak_vals, color=leak_colors, edgecolor="#30363d", linewidth=0.8, width=0.5)
axes[2].set_title(f"Leakage Diagnostic — Risk: {leakage['leakage_risk']}")
axes[2].set_ylabel("Value")
for bar, val in zip(bars, leak_vals):
    axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                 f"{val:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#c9d1d9")

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig1_model_comparison.png", dpi=300, bbox_inches="tight")
print("✓ Saved fig1_model_comparison.png")
plt.close()

# ═══════════════════════════════════════════════════════════════
# FIGURE 2: Feature Importance (Top 20)
# ═══════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(12, 8))
fi = feat_imp["XGBoost_Judge"]
features = fi["features"][:20][::-1]
importances = fi["importances"][:20][::-1]

# Color-code by feature type
bar_colors = []
for f in features:
    if f.startswith("nn_emb"):
        bar_colors.append(CYAN)
    elif f == "rf_tc_prediction":
        bar_colors.append(GREEN)
    elif f.startswith("interact_") or f.startswith("ratio_") or f.startswith("cv_") or f.startswith("crystal_") or f.startswith("diel_") or f.startswith("cryo_"):
        bar_colors.append(PURPLE)
    else:
        bar_colors.append(ACCENT)

ax.barh(range(len(features)), importances, color=bar_colors, edgecolor="#30363d", height=0.7)
ax.set_yticks(range(len(features)))
ax.set_yticklabels(features, fontsize=9)
ax.set_xlabel("Feature Importance (XGBoost Gain)")
ax.set_title("Top 20 Feature Importances — XGBoost Judge", fontsize=16)

# Legend
legend_patches = [
    mpatches.Patch(color=CYAN, label="NN Embeddings"),
    mpatches.Patch(color=GREEN, label="RF Prediction"),
    mpatches.Patch(color=PURPLE, label="Engineered (Physics)"),
    mpatches.Patch(color=ACCENT, label="Original UCI"),
]
ax.legend(handles=legend_patches, loc="lower right", fontsize=9, framealpha=0.8,
          edgecolor="#30363d", facecolor="#161b22")

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig2_feature_importance.png", dpi=300, bbox_inches="tight")
print("✓ Saved fig2_feature_importance.png")
plt.close()

# ═══════════════════════════════════════════════════════════════
# FIGURE 3: Qubit Suitability Score Distribution
# ═══════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Histogram
scores = full_ranking["qubit_suitability_score"].values
axes[0].hist(scores, bins=60, color=ACCENT, edgecolor="#30363d", alpha=0.85)
axes[0].axvline(x=rank_stats["score_mean"], color=YELLOW, linestyle="--", linewidth=2, label=f"Mean: {rank_stats['score_mean']:.3f}")
axes[0].axvline(x=rank_stats["score_mean"] + rank_stats["score_std"], color=ORANGE, linestyle=":", linewidth=1.5, label=f"+1σ: {rank_stats['score_mean'] + rank_stats['score_std']:.3f}")
axes[0].set_xlabel("Qubit Suitability Score")
axes[0].set_ylabel("Number of Materials")
axes[0].set_title("Score Distribution Across 21,197 Materials")
axes[0].legend(fontsize=10, framealpha=0.8, edgecolor="#30363d", facecolor="#161b22")

# Score vs Predicted Tc
sc = axes[1].scatter(
    full_ranking["predicted_Tc_K"],
    full_ranking["qubit_suitability_score"],
    c=full_ranking["qubit_suitability_score"],
    cmap="cool",
    s=3, alpha=0.4, edgecolors="none",
)
# Highlight top 20
top20 = full_ranking.head(20)
axes[1].scatter(top20["predicted_Tc_K"], top20["qubit_suitability_score"],
                c=RED, s=40, edgecolors="white", linewidths=0.5, zorder=5, label="Top 20")
axes[1].set_xlabel("Predicted Tc (K)")
axes[1].set_ylabel("Qubit Suitability Score")
axes[1].set_title("Score vs Predicted Tc")
axes[1].legend(fontsize=10, framealpha=0.8, edgecolor="#30363d", facecolor="#161b22")
plt.colorbar(sc, ax=axes[1], label="Score", pad=0.02)

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig3_score_distribution.png", dpi=300, bbox_inches="tight")
print("✓ Saved fig3_score_distribution.png")
plt.close()

# ═══════════════════════════════════════════════════════════════
# FIGURE 4: Top 10 Candidate Radar Chart
# ═══════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))

categories = ["SM/MA\nScore", "JTB\nScore", "SA\nScore", "TLS\nScore", "Cryo\nScore"]
N = len(categories)
angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
angles += angles[:1]  # close the polygon

radar_colors = [ACCENT, GREEN, CYAN, ORANGE, PURPLE, YELLOW, RED, "#ff79c6", "#8be9fd", "#bd93f9"]

for i in range(min(5, len(top50))):
    row = top50.iloc[i]
    values = [row["sm_ma_score"], row["jtb_score"], row["sa_score"], row["tls_score"], row["cryo_score"]]
    values += values[:1]
    ax.plot(angles, values, "o-", linewidth=2, color=radar_colors[i], label=f"Rank {i+1}", markersize=5)
    ax.fill(angles, values, color=radar_colors[i], alpha=0.08)

ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, fontsize=11)
ax.set_ylim(0, 1.1)
ax.set_title("Top 5 Candidate Material Profiles", fontsize=16, pad=30)
ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=10,
          framealpha=0.8, edgecolor="#30363d", facecolor="#161b22")

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig4_candidate_radar.png", dpi=300, bbox_inches="tight")
print("✓ Saved fig4_candidate_radar.png")
plt.close()

# ═══════════════════════════════════════════════════════════════
# FIGURE 5: Loss Channel Breakdown (Top 50)
# ═══════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Donut chart of average channel contributions
channel_names = ["Substrate-Metal\n(SM/MA)", "Josephson Tunnel\nBarrier (JTB)",
                 "Substrate-Air\n(SA)", "TLS Defect\nDensity", "Cryogenic\nCompatibility"]
channel_means = [
    top50["sm_ma_score"].mean(),
    top50["jtb_score"].mean(),
    top50["sa_score"].mean(),
    top50["tls_score"].mean(),
    top50["cryo_score"].mean(),
]
donut_colors = [GREEN, ACCENT, ORANGE, PURPLE, CYAN]

wedges, texts, autotexts = axes[0].pie(
    channel_means, labels=channel_names, autopct="%1.1f%%",
    colors=donut_colors, startangle=90, pctdistance=0.8,
    textprops={"fontsize": 9, "color": "#c9d1d9"},
    wedgeprops={"edgecolor": "#0d1117", "linewidth": 2},
)
circle = plt.Circle((0, 0), 0.55, fc="#0d1117")
axes[0].add_artist(circle)
axes[0].set_title("Avg Channel Contribution (Top 50)", fontsize=13)

# Box plot of channel scores for top 50
channel_data = [top50["sm_ma_score"], top50["jtb_score"], top50["sa_score"],
                top50["tls_score"], top50["cryo_score"]]
bp = axes[1].boxplot(channel_data, patch_artist=True, labels=["SM/MA", "JTB", "SA", "TLS", "Cryo"],
                     medianprops={"color": "#f0f6fc", "linewidth": 2},
                     whiskerprops={"color": "#8b949e"},
                     capprops={"color": "#8b949e"},
                     flierprops={"markerfacecolor": RED, "markersize": 4})
for patch, color in zip(bp["boxes"], donut_colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
    patch.set_edgecolor("#30363d")
axes[1].set_title("Channel Score Spread (Top 50 Candidates)", fontsize=13)
axes[1].set_ylabel("Score")

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig5_channel_breakdown.png", dpi=300, bbox_inches="tight")
print("✓ Saved fig5_channel_breakdown.png")
plt.close()

# ═══════════════════════════════════════════════════════════════
# FIGURE 6: Predicted vs Actual Tc
# ═══════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(8, 8))

pred = full_ranking["predicted_Tc_K"].values
actual = full_ranking["actual_Tc_K"].values

ax.scatter(actual, pred, c=ACCENT, s=4, alpha=0.3, edgecolors="none")
# Perfect prediction line
lims = [0, max(actual.max(), pred.max()) * 1.05]
ax.plot(lims, lims, "--", color=RED, linewidth=2, label="Perfect prediction", alpha=0.8)

ax.set_xlabel("Actual Tc (K)", fontsize=13)
ax.set_ylabel("Predicted Tc (K)", fontsize=13)
ax.set_title(f"Predicted vs Actual Tc — Test R² = {summary['test_r2']:.4f}", fontsize=15)
ax.set_xlim(lims)
ax.set_ylim(lims)
ax.set_aspect("equal")
ax.legend(fontsize=11, framealpha=0.8, edgecolor="#30363d", facecolor="#161b22")

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig6_predicted_vs_actual.png", dpi=300, bbox_inches="tight")
print("✓ Saved fig6_predicted_vs_actual.png")
plt.close()

# ═══════════════════════════════════════════════════════════════
# FIGURE 7: Pipeline Architecture Summary
# ═══════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(16, 6))
ax.set_xlim(0, 10)
ax.set_ylim(0, 4)
ax.axis("off")
ax.set_title("Stacked Generalization Pipeline — Architecture Summary", fontsize=18, fontweight="bold", pad=20)

# Stage boxes
stages = [
    {"x": 0.3, "y": 1.2, "w": 2.2, "h": 1.8, "label": "STAGE 1\nFeature Extractors",
     "details": f"Random Forest\nOOF R²: {summary['stage1_rf_oof_r2']:.4f}\n\nNeural Network\nOOF R²: {summary['stage1_nn_oof_r2']:.4f}",
     "color": GREEN},
    {"x": 3.5, "y": 1.2, "w": 2.2, "h": 1.8, "label": "META-FUSION\nMATRIX",
     "details": f"149 Original\n+ 1 RF Prediction\n+ 32 NN Embeddings\n= {summary['feature_counts']['meta_matrix']} features",
     "color": ACCENT},
    {"x": 6.7, "y": 1.2, "w": 2.8, "h": 1.8, "label": "STAGE 3\nXGBoost Judge",
     "details": f"Val R²: {summary['stage3_val_r2']:.4f}\nTest R²: {summary['test_r2']:.4f}\nMAE: {summary['test_mae']:.1f} K\nRMSE: {summary['test_rmse']:.1f} K",
     "color": ORANGE},
]

for s in stages:
    box = FancyBboxPatch((s["x"], s["y"]), s["w"], s["h"],
                          boxstyle="round,pad=0.1", facecolor=s["color"],
                          alpha=0.15, edgecolor=s["color"], linewidth=2)
    ax.add_patch(box)
    ax.text(s["x"] + s["w"]/2, s["y"] + s["h"] - 0.2, s["label"],
            ha="center", va="top", fontsize=12, fontweight="bold", color=s["color"])
    ax.text(s["x"] + s["w"]/2, s["y"] + s["h"]/2 - 0.15, s["details"],
            ha="center", va="center", fontsize=9, color="#c9d1d9", linespacing=1.4)

# Arrows
for x_start, x_end in [(2.5, 3.5), (5.7, 6.7)]:
    ax.annotate("", xy=(x_end, 2.1), xytext=(x_start, 2.1),
                arrowprops=dict(arrowstyle="->", color="#c9d1d9", lw=2.5))

# Bottom info bar
info_text = (f"Materials: {summary['total_materials']:,}  |  "
             f"Features: {summary['feature_counts']['total_input']}  |  "
             f"Leakage Risk: {leakage['leakage_risk']}  |  "
             f"Time: {summary['elapsed_seconds']:.0f}s")
ax.text(5, 0.5, info_text, ha="center", va="center", fontsize=11,
        color="#8b949e", style="italic",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#21262d", edgecolor="#30363d"))

plt.savefig(f"{OUTPUT_DIR}/fig7_pipeline_architecture.png", dpi=300, bbox_inches="tight")
print("✓ Saved fig7_pipeline_architecture.png")
plt.close()

print(f"\n✅ All 7 figures saved to {OUTPUT_DIR}/")
