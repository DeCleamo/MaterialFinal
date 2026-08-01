import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

def setup_paper_style():
    """Configure matplotlib for publication-quality figures."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 11,
        "axes.labelsize": 13,
        "axes.titlesize": 14,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

def plot_score_distribution(ranking, output_dir="results/plots"):
    setup_paper_style()
    os.makedirs(output_dir, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(8, 5))
    scores = ranking["qubit_suitability_score"].values
    
    sns.histplot(scores, bins=50, color="#2196F3", edgecolor="white", alpha=0.8, ax=ax)
    
    p99 = np.percentile(scores, 99)
    ax.axvline(p99, color="#E53935", linestyle="--", linewidth=2, label=f"99th Percentile: {p99:.3f}")
    
    ax.set_xlabel("Qubit Suitability Score")
    ax.set_ylabel("Number of Materials")
    ax.set_title("Distribution of Qubit Suitability Scores (N=21,197)", pad=15, fontweight="bold")
    ax.legend()
    
    path = os.path.join(output_dir, "score_distribution.png")
    plt.savefig(path)
    plt.close()
    print(f"Saved {path}")

def plot_tc_scatter(ranking, output_dir="results/plots"):
    setup_paper_style()
    os.makedirs(output_dir, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Filter out extreme outliers for a cleaner plot (Tc > 150K)
    mask = (ranking["actual_Tc_K"] < 150) & (ranking["predicted_Tc_K"] < 150)
    filtered = ranking[mask]
    
    # Plot density scatter using seaborn
    ax.scatter(filtered["actual_Tc_K"], filtered["predicted_Tc_K"], 
               alpha=0.3, color="#7B2FBE", s=10, edgecolor="none")
    
    # Parity line
    lims = [0, 150]
    ax.plot(lims, lims, "k--", alpha=0.75, zorder=0, label="Perfect Prediction")
    
    ax.set_xlim([0, 150])
    ax.set_ylim([0, 150])
    
    ax.set_xlabel("Actual $T_c$ (K)")
    ax.set_ylabel("Predicted $T_c$ (K)")
    ax.set_title("Critical Temperature Prediction (Test + Train Sets)", pad=15, fontweight="bold")
    ax.legend(loc="upper left")
    
    path = os.path.join(output_dir, "tc_scatter.png")
    plt.savefig(path)
    plt.close()
    print(f"Saved {path}")

def plot_top_candidates(ranking, top_n=15, output_dir="results/plots"):
    setup_paper_style()
    os.makedirs(output_dir, exist_ok=True)
    
    # Get top unique formulas
    top_candidates = ranking.drop_duplicates(subset=["formula"]).head(top_n)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Bar plot
    y_pos = np.arange(top_n)
    scores = top_candidates["qubit_suitability_score"].values
    formulas = top_candidates["formula"].values
    
    colors = ["#FF6B35" if "Nb" in f or "Al" in f or "Ta" in f else "#2196F3" for f in formulas]
    
    bars = ax.barh(y_pos, scores, align='center', color=colors, edgecolor="none")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(formulas, fontweight="bold")
    ax.invert_yaxis()  # labels read top-to-bottom
    
    ax.set_xlabel("Qubit Suitability Score")
    ax.set_title(f"Top {top_n} Unique Qubit Material Candidates", pad=15, fontweight="bold")
    
    # Add labels on bars
    for i, bar in enumerate(bars):
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2, 
                f'{scores[i]:.3f}', 
                va='center', ha='left', fontsize=9)
    
    # Add a custom legend for known materials
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#FF6B35', label='Known/Standard Qubit Materials'),
        Patch(facecolor='#2196F3', label='Novel Candidates')
    ]
    ax.legend(handles=legend_elements, loc='lower right')
    
    ax.set_xlim(0, max(scores) * 1.1)
    
    path = os.path.join(output_dir, "top_candidates_bar.png")
    plt.savefig(path)
    plt.close()
    print(f"Saved {path}")

if __name__ == "__main__":
    ranking = pd.read_csv("results/rankings/full_ranking.csv")
    plot_score_distribution(ranking)
    plot_tc_scatter(ranking)
    plot_top_candidates(ranking, top_n=15)
    print("All plots generated successfully.")
