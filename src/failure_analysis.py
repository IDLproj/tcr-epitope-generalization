import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


# Keep these model settings and give each one a short column name
SELECT = {
    ("dual_branch_cnn", "full"): "cnn",
    ("esm2_pooled_mlp", "full"): "esm",
    ("dual_branch_cnn_esm", "full"): "esm_cnn",
    ("lr", "concat"): "lr",
}

# Models drawn on the scatter panel (LR is left out for legibility)
SCATTER_MODELS = ["cnn", "esm", "esm_cnn"]
COLOUR = {"cnn": "#0072B2", "esm": "#E69F00", "esm_cnn": "#CC79A7"}
MARKER = {"cnn": "o", "esm": "s", "esm_cnn": "D"}
NAME = {"cnn": "CNN (full)", "esm": "ESM-2 MLP", "esm_cnn": "ESM-2 + CNN", "lr": "Logistic regression"}
TEXT = "#333333"
MUTED = "#767676"

# Highlight cases where one model leads by more than 0.15 AUROC points
GAP = 0.15

# Put each model's AUROC in its own column
def build_wide(path):
    metrics = pd.read_csv(path)

    # Find the short name for each model and setting pair
    model_settings = zip(metrics["model"], metrics["setting"])
    metrics["tag"] = [SELECT.get(pair) for pair in model_settings]
    # Keep only rows for the selected models and settings.
    selected_metrics = metrics[metrics["tag"].notna()]

    # Put the model scores side by side for each epitope and seed
    row_columns = ["peptide", "seed", "dist_norm", "dist_bin", "n", "n_pos"]
    model_scores = selected_metrics.pivot_table(
        index=row_columns,
        columns="tag",
        values="auc",
    )
    model_scores = model_scores.reset_index()

    # A positive gap means CNN scored higher
    # A negative gap means ESM-2 did
    model_scores["gap"] = model_scores["cnn"] - model_scores["esm"]

    # Flag cases where both models scored below chance.
    cnn_below_chance = model_scores["cnn"] < 0.5
    esm_below_chance = model_scores["esm"] < 0.5
    model_scores["both_fail"] = cnn_below_chance & esm_below_chance

    return model_scores

# Check how AUROC ranks relate to distance and test-set size
def correlations(wide):
    correlation_rows = []

    for model_tag in ["cnn", "esm", "esm_cnn", "lr"]:
        # Skip models with no score column.
        if model_tag not in wide.columns:
            continue

        model_rows = wide[wide[model_tag].notna()]
        if len(model_rows) < 5:
            continue
        scores = model_rows[model_tag]
        distances = model_rows["dist_norm"]
        test_row_counts = model_rows["n"]

        # Compare ranks using spearman correlation
        distance_rho, distance_p = spearmanr(distances, scores)
        sample_size_rho, sample_size_p = spearmanr(test_row_counts, scores)

        correlation_rows.append({
            "model": NAME.get(model_tag, model_tag),
            "n_points": len(model_rows),
            "rho_distance": round(distance_rho, 3),
            "p_distance": round(distance_p, 4),
            "rho_sample_size": round(sample_size_rho, 3),
            "p_sample_size": round(sample_size_p, 4),
        })

    return pd.DataFrame(correlation_rows)

# Plot AUROC against distance for CNN and ESM-2
def panel_scatter(ax, wide):
    # Draw the chance reference line.
    ax.axhline(0.5, color=MUTED, linestyle="--", linewidth=1, zorder=1)

    for model_tag in SCATTER_MODELS:
        # Skip a model with no per-epitope scores (e.g. not yet evaluated)
        if model_tag not in wide.columns:
            continue
        model_rows = wide[wide[model_tag].notna()]
        if len(model_rows) < 2:
            continue
        distances = model_rows["dist_norm"]
        scores = model_rows[model_tag]
        marker_areas = np.sqrt(model_rows["n"]) * 1.1

        # Spearman correlation on this model's own points, shown in the legend
        rho, _ = spearmanr(distances, scores)

        ax.scatter(
            distances,
            scores,
            s=marker_areas,
            facecolor=COLOUR[model_tag],
            edgecolor="white",
            linewidth=0.6,
            alpha=0.75,
            marker=MARKER[model_tag],
            label=f"{NAME[model_tag]} (Spearman rho {rho:+.2f})",
            zorder=3,
        )
        slope, intercept = np.polyfit(distances, scores, 1)
        line_distances = np.linspace(distances.min(), distances.max(), 50)
        line_scores = slope * line_distances + intercept

        ax.plot(line_distances,line_scores,color=COLOUR[model_tag], linewidth=1.6, linestyle="-", alpha=0.9, zorder=2,)


    ax.set_xlabel("Normalized edit distance to nearest training epitope", fontsize=9.5, color=TEXT)
    ax.set_ylabel("Per-epitope AUROC", fontsize=10, color=TEXT)
    ax.set_title("Per-epitope performance vs distance", fontsize=11, color=TEXT, pad=12)
    ax.text(0.655, 0.503, "chance", color=MUTED, fontsize=8, va="bottom")

# Plot how often CNN and ESM-2 differ in AUROC
def panel_gap(ax, wide):
    score_gaps = wide["gap"]
    ax.axvline(0, color=MUTED, linestyle="--", linewidth=1, zorder=1)
    histogram_edges = np.arange(-0.25, 0.32, 0.025)
    ax.hist(score_gaps, bins=histogram_edges, color=MUTED, edgecolor="white", linewidth=0.8,zorder=3)

    # Count cases on either side of the gap threshold
    cnn_ahead_count = int((score_gaps > GAP).sum())
    esm_ahead_count = int((score_gaps < -GAP).sum())
    ax.axvline(GAP, color=COLOUR["cnn"], linewidth=1.2, linestyle=":", zorder=4)
    ax.axvline(-GAP, color=COLOUR["esm"], linewidth=1.2, linestyle=":", zorder=4)

    # Place the counts near the top of the plot
    annotation_height = ax.get_ylim()[1] * 0.88
    ax.text( GAP + 0.012, annotation_height, f"CNN ahead\nby >{GAP}\n{cnn_ahead_count} cases", fontsize=8.5, color=COLOUR["cnn"], va="top")
    ax.text(-GAP - 0.012, annotation_height, f"ESM-2 ahead\nby >{GAP}\n{esm_ahead_count} case", fontsize=8.5, color=COLOUR["esm"], va="top", ha="right")

    ax.set_xlabel("Per-epitope AUROC difference (CNN minus ESM-2)", fontsize=9.5, color=TEXT)
    ax.set_ylabel("Epitope-seed points", fontsize=10, color=TEXT)
    ax.set_title("Where the models disagree", fontsize=11, color=TEXT, pad=12)

# Apply the same styling to both plots
def tidy(ax):
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color("#CCCCCC")
    ax.tick_params(colors=MUTED, labelsize=9)


def main():
    # Read the input and output paths from the command line.
    parser = argparse.ArgumentParser(description="Failure and disagreement analysis")
    parser.add_argument(
        "--per-epitope",
        type=Path,
        default=Path("results/metrics/per_epitope_with_distance.csv"),
    )
    parser.add_argument(
        "--out-fig",
        type=Path,
        default=Path("results/figures/failure_analysis.png"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("results/metrics"))
    args = parser.parse_args()

    # Build the model comparison table and calculate rank correlations
    model_scores = build_wide(args.per_epitope)
    correlation_table = correlations(model_scores)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model_scores.round(4).to_csv(args.out_dir / "failure_analysis.csv", index=False)
    correlation_table.to_csv(args.out_dir / "failure_correlations.csv", index=False)

    # Find cases where both models scored below 0.5.
    both_below_chance = model_scores[model_scores["both_fail"]].copy()
    both_below_chance["total"] = both_below_chance["cnn"] + both_below_chance["esm"]
    both_below_chance = both_below_chance.sort_values("total")
    report_columns = ["peptide", "seed", "dist_norm", "dist_bin", "n", "cnn", "esm"]
    # Show the ESM-2 + CNN score alongside (blank for seeds it wasn't run on)
    if "esm_cnn" in model_scores.columns:
        report_columns.append("esm_cnn")
    failure_table = both_below_chance[report_columns].round(3)
    failure_table.to_csv(args.out_dir / "table_universal_failures.csv", index=False)

    # Take the eight largest and eight smallest CNN-minus-ESM-2 gaps
    gap_columns = report_columns + ["gap"]
    largest_cnn_gaps = model_scores.nlargest(8, "gap")[gap_columns].round(3)
    largest_esm_gaps = model_scores.nsmallest(8, "gap")[gap_columns].round(3)
    failure_count = len(both_below_chance)
    total_count = len(model_scores)
    distinct_failed_epitopes = both_below_chance["peptide"].nunique()
    failure_fraction = failure_count / total_count

    # Assemble the Markdown report from the tables and counts.
    report_lines = [
        "## Epitopes where both models fail (AUROC below chance)\n",
        failure_table.to_markdown(index=False),
        f"\n{failure_count} of {total_count} epitope-seed points "
        f"({failure_fraction:.0%}), {distinct_failed_epitopes} distinct epitopes.\n",
        "\n## Largest CNN advantage\n",
        largest_cnn_gaps.to_markdown(index=False),
        "\n\n## Largest ESM-2 advantage\n",
        largest_esm_gaps.to_markdown(index=False),
        "\n\n## Rank correlations\n",
        correlation_table.to_markdown(index=False),
        "\n",
    ]

    report_path = args.out_dir / "table_failure_cases.md"
    report_path.write_text("\n".join(report_lines))

    # Draw the scatter plot
    figure, (scatter_ax, gap_ax) = plt.subplots(1, 2, figsize=(11.0, 4.4))
    panel_scatter(scatter_ax, model_scores)
    panel_gap(gap_ax, model_scores)
    tidy(scatter_ax)
    tidy(gap_ax)

    # Add ledgend 
    legend_handles, legend_labels = scatter_ax.get_legend_handles_labels()
    figure.legend(legend_handles, legend_labels, loc="lower center", ncol=len(legend_labels), frameon=False, bbox_to_anchor=(0.5, 1.00), fontsize=9.5, labelcolor=TEXT)
    figure.suptitle("Failure analysis: distance explains little of the epitope-level variation", fontsize=12.5, color=TEXT, y=1.14, x=0.012, ha="left")

    note = (
        "Each point is one held-out epitope in one seed. Larger markers represent "
        "more test rows.\nLines are least-squares fits. All models use full inputs on RN/hard; "
        "ESM-2 + CNN has 1 seed (seed 0), the others 5.\nThe right panel compares CNN and ESM-2 MLP only. "
        "Logistic regression (1 seed) is omitted from the scatter\nfor legibility but is included in the correlation table."
    )
    figure.text( 0.012, -0.22, note, fontsize=8, color=MUTED, ha="left", linespacing=1.5)

    # Save the same figure as a PNG and a PDF
    args.out_fig.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = args.out_fig.with_suffix(".pdf")
    figure.savefig(args.out_fig, dpi=300, bbox_inches="tight", facecolor="white")
    figure.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    cnn_ahead_count = (model_scores["gap"] > GAP).sum()
    esm_ahead_count = (model_scores["gap"] < -GAP).sum()

    print(correlation_table.to_string(index=False))
    print(
        f"\nboth-fail points: {failure_count} of {total_count} "
        f"({distinct_failed_epitopes} distinct epitopes)"
    )
    print(
        f"CNN ahead by >{GAP}: {cnn_ahead_count}   "
        f"ESM ahead by >{GAP}: {esm_ahead_count}"
    )
    print(f"\nwritten: {args.out_fig} (+ pdf), and 4 files in {args.out_dir}")


if __name__ == "__main__":
    main()