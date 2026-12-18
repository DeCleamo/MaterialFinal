"""Generate figures from current held-out-system and screening results."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def setup_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def save_figure(fig, output_dir, stem):
    fig.savefig(output_dir / f"{stem}.png")
    fig.savefig(output_dir / f"{stem}.pdf")
    plt.close(fig)


def plot_family_holdout(summary, output_dir):
    rf = summary["supervised_random_forest"]
    interpolator = summary["same_system_composition_interpolator"]
    protocols = summary["fixed_model_split_benchmark"]["protocols"]
    protocol_order = ["random_row", "exact_composition", "element_system"]
    protocol_labels = ["Random rows", "Held-out\ncomposition", "Held-out\nelement system"]
    model_order = [
        "median_baseline",
        "ridge",
        "random_forest",
        "hist_gradient_boosting",
    ]
    model_labels = [
        "Median",
        "Ridge",
        "Random Forest",
        "HistGradientBoosting",
    ]
    colors = ["#9AA5B1", "#66A61E", "#2878B5", "#D98C3F"]

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4))
    x = np.arange(len(protocol_order))
    width = 0.19
    max_mae = max(
        protocols[protocol]["models"][model]["mae_K"]
        for protocol in protocol_order for model in model_order
    )
    for model_index, (model, label, color) in enumerate(
        zip(model_order, model_labels, colors)
    ):
        values = [
            protocols[protocol]["models"][model]["mae_K"]
            for protocol in protocol_order
        ]
        axes[0].bar(
            x + (model_index - (len(model_order) - 1) / 2) * width,
            values,
            width,
            color=color,
            label=label,
        )
    axes[0].set_ylabel("Pooled out-of-fold MAE (K)")
    axes[0].set_title("Fixed models across split protocols")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(protocol_labels)
    axes[0].set_ylim(0, max_mae * 1.2)
    axes[0].legend(frameon=False, fontsize=7, loc="upper left")

    coverage = [
        rf["prediction_coverage"] * 100,
        interpolator["interpolator_coverage"] * 100,
    ]
    bars = axes[1].bar(
        ["Descriptor RF", "Same-system\ninterpolator"],
        coverage,
        color=["#2878B5", "#D98C3F"],
        width=0.62,
    )
    axes[1].set_ylabel("Held-out records with a prediction (%)")
    axes[1].set_title("Prediction coverage")
    axes[1].set_ylim(0, 110)
    for bar, value in zip(bars, coverage):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            max(value + 3, 3),
            f"{value:.1f}%",
            ha="center",
            va="bottom",
        )
    axes[1].text(
        0.5,
        -0.25,
        "RF coverage is unconditional prediction availability, not confidence.",
        transform=axes[1].transAxes,
        ha="center",
        va="top",
        fontsize=8,
    )
    fig.suptitle("Five-fold cross-validation under increasing split difficulty", y=1.03)
    fig.tight_layout()
    save_figure(fig, output_dir, "element_system_holdout")


def plot_candidate_estimates(csv_path, output_dir):
    proposals = pd.read_csv(csv_path)
    estimates = proposals.dropna(subset=["tc_predicted_K"]).copy()
    if estimates.empty:
        raise ValueError(f"No supported candidate estimates found in {csv_path}.")

    estimates = estimates.sort_values(["crystal_prototype", "formula"])
    positions = np.arange(len(estimates))
    lows = estimates["tc_predicted_K"] - estimates["tc_estimate_low_K"]
    highs = estimates["tc_estimate_high_K"] - estimates["tc_predicted_K"]
    colors = [
        "#D98C3F" if prototype == "rocksalt" else "#2878B5"
        for prototype in estimates["crystal_prototype"]
    ]

    fig, ax = plt.subplots(figsize=(8, 4.3))
    for position, row, color, low, high in zip(positions, estimates.itertuples(), colors, lows, highs):
        ax.errorbar(
            position,
            row.tc_predicted_K,
            yerr=np.array([[low], [high]]),
            fmt="o",
            color=color,
            ecolor=color,
            capsize=4,
            markersize=6,
        )
    ax.set_xticks(positions)
    ax.set_xticklabels(estimates["formula"], rotation=20, ha="right")
    ax.set_ylabel("Estimated $T_c$ (K)")
    ax.set_title("Supported composition-screening estimates")
    ax.legend(handles=[
        Patch(color="#2878B5", label="BCC alloy"),
        Patch(color="#D98C3F", label="Rocksalt nitride"),
    ], loc="upper right", frameon=False)
    ax.text(
        0.5,
        -0.32,
        "Bars show the stored empirical error ranges (90th-percentile absolute errors); "
        "they are not calibrated per-candidate prediction intervals.",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=8,
        wrap=True,
    )
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save_figure(fig, output_dir, "supported_candidate_estimates")


def main():
    summary_path = RESULTS / "family_holdout" / "summary.json"
    proposal_path = RESULTS / "electrode_screening" / "proposed_compositions.csv"
    output_dir = RESULTS / "family_holdout" / "figures"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Run evaluate_family_generalization.py first: {summary_path}")
    if not proposal_path.is_file():
        raise FileNotFoundError(f"Missing current proposal table: {proposal_path}")

    setup_style()
    summary = json.loads(summary_path.read_text())
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_family_holdout(summary, output_dir)
    plot_candidate_estimates(proposal_path, output_dir)
    print(f"Generated current-result figures in {output_dir}")


if __name__ == "__main__":
    main()
