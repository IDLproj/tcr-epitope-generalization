import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# Show the distance groups in this order on the x-axis
BIN_ORDER = ["near", "mid", "far"]
BIN_TITLES = {
    "near": "Near\n(≤ 0.25)",
    "mid": "Mid\n(> 0.25 to 0.50)",
    "far": "Far\n(> 0.50)",
}

# Each entry gives the model, setting, legend label, colour, and marker
SERIES = [
    ("dual_branch_cnn", "full", "CNN (full)", "#0072B2", "o"),
    ("esm2_pooled_mlp", "full", "ESM-2 MLP", "#E69F00", "s"),
    ("dual_branch_cnn_esm", "full", "ESM-2 + CNN", "#CC79A7", "D"),
    ("lr", "concat", "Logistic regression", "#009E73", "^"),
]
TEXT = "#333333"
MUTED = "#767676"

# Draw one metric panel with a reference line and error bars
def panel(ax, data, metric, lo, hi, baseline, baseline_label, title, ylabel):
    # Spread the models evenly around each bin so their markers don't overlap
    spacing = 0.09
    centre = (len(SERIES) - 1) / 2
    model_offsets = [(i - centre) * spacing for i in range(len(SERIES))]

    # Draw and label the reference line for this metric
    ax.axhline(baseline, color=MUTED, linestyle="--", linewidth=1, zorder=1)
    ax.text(2.44, baseline, baseline_label,color=MUTED,fontsize=8,va="bottom",ha="left")
    for model_style, offset in zip(SERIES, model_offsets):
        model, setting, label, colour, marker = model_style
        # Select model and put its rows in Near, Mid, Far order
        model_rows = data[(data["model"] == model) & (data["setting"] == setting)]
        if model_rows.empty:
            print(f"  skipping {label}: no rows for {model}/{setting} in the CI summary")
            continue
        model_rows = model_rows.set_index("dist_bin")
        model_rows = model_rows.reindex(BIN_ORDER)
        x_positions = [position + offset for position in range(len(BIN_ORDER))]
        scores = model_rows[metric].to_numpy()
        lower_bounds = model_rows[lo].to_numpy()
        upper_bounds = model_rows[hi].to_numpy()
        error_below = scores - lower_bounds
        error_above = upper_bounds - scores

        ax.errorbar(
            x_positions,
            scores,
            yerr=[error_below, error_above],
            color=colour,
            marker=marker,
            markersize=7,
            linewidth=2,
            capsize=4,
            capthick=1.4,
            elinewidth=1.4,
            label=label,
            zorder=3,
            markeredgecolor="white",
            markeredgewidth=1.0,
        )

    # Add the bin names and metric labels.
    bin_labels = []
    for distance_bin in BIN_ORDER:
        # Look up the label for this bin and add it to the list.
        label = BIN_TITLES[distance_bin]
        bin_labels.append(label)
    ax.set_xticks(range(len(BIN_ORDER)))
    ax.set_xticklabels(bin_labels, fontsize=9, color=TEXT)
    ax.set_xlim(-0.45, 2.75)
    ax.set_ylabel(ylabel, fontsize=10, color=TEXT)
    ax.set_title(title, fontsize=11, color=TEXT, pad=14)

    ax.grid(axis="y", color="#E6E6E6", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color("#CCCCCC")

    ax.tick_params(colors=MUTED, labelsize=9)


def main():
    # Read the input and output 
    parser = argparse.ArgumentParser(description="Main performance-vs-distance figure")
    parser.add_argument(
        "--ci",
        type=Path,
        default=Path("results/metrics/bootstrap_ci_summary.csv"),
    )
    parser.add_argument(
        "--distance",
        type=Path,
        default=Path("results/distance/nearest_train_all_seeds.csv"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/figures/performance_vs_distance.png"),
    )
    args = parser.parse_args()

    # Load the scores and confidence interval bounds
    metric_summary = pd.read_csv(args.ci)
    distances = pd.read_csv(args.distance)
    distances = distances.dropna(subset=["peptide"])

    # The AUPRC reference line is the fraction of test rows that are positive
    positive_test_rows = distances["n_pos"].sum()
    total_test_rows = distances["n"].sum()
    positive_fraction = positive_test_rows / total_test_rows

    # Create two plots side by side
    figure, (auroc_ax, auprc_ax) = plt.subplots(1, 2, figsize=(11.0, 4.6))
    panel(auroc_ax, metric_summary, metric="auc", lo="auc_lo", hi="auc_hi", baseline=0.5, baseline_label="chance", title="Discrimination (AUROC)", ylabel="AUROC")
    panel(auprc_ax,metric_summary,metric="aupr",lo="aupr_lo",hi="aupr_hi",baseline=positive_fraction,baseline_label="base rate",title="Precision-recall (AUPRC)",ylabel="AUPRC")

    # Use the full CNN rows to get the average epitope count in each bin
    cnn_summary = metric_summary[(metric_summary["model"] == "dual_branch_cnn")& (metric_summary["setting"] == "full")]
    cnn_summary = cnn_summary.set_index("dist_bin")

    bin_count_labels = []
    for distance_bin in BIN_ORDER:
        epitope_count = cnn_summary.loc[distance_bin, "n_epitopes"]
        bin_name = distance_bin.capitalize()
        bin_count_labels.append(f"{bin_name} {epitope_count:.0f}")

    # Join the count labels into one line for the figure note.
    counts_text = ", ".join(bin_count_labels)
    note = (
        "Held-out epitopes grouped by normalized edit distance to the nearest "
        "training epitope.\n"
        "Scores are means across 5 seeds for CNN and ESM-2 MLP and use 1 seed for ESM-2 + CNN and LR. "
        "Error bars show 95% epitope bootstrap bounds averaged across seeds.\n"
        f"Average epitopes per seed for CNN ({counts_text})."
    )
    figure.text(0.012,-0.10,note,fontsize=8,color=MUTED,ha="left",linespacing=1.5)

    # Use the labels from the AUROC panel for the shared legend
    legend_handles, legend_labels = auroc_ax.get_legend_handles_labels()
    figure.legend(legend_handles,legend_labels,loc="lower center",ncol=len(legend_labels),frameon=False,bbox_to_anchor=(0.5, 1.00),fontsize=9.5,labelcolor=TEXT)
    figure.suptitle("Model performance degrades as held-out epitopes become less similar to training",fontsize=12.5,color=TEXT,y=1.14,x=0.012,ha="left")

    # Save the figure as both a PNG and a PDF
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = args.out.with_suffix(".pdf")
    figure.savefig(args.out, dpi=300, bbox_inches="tight", facecolor="white")
    figure.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    print(f"Saved {args.out} and {pdf_path}")
    print(f"Positive test rows used for the AUPRC reference line — {positive_fraction:.2%}")


if __name__ == "__main__":
    main()