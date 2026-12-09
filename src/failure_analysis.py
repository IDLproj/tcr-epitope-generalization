import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# make sure these variables are the same as what is under bootstrap_ci.py
SELECT = {
    ("dual_branch_cnn", "full"): "cnn",
    ("esm2_pooled_mlp", "full"): "esm",
    ("dual_branch_cnn_esm", "full"): "esm_cnn",
    ("lr", "concat"): "lr",
}

# These are house keeping things. set the model name, color etc. 
SCATTER_MODELS = ["cnn", "esm", "esm_cnn"]
COLOUR = {"cnn": "#0072B2", "esm": "#E69F00", "esm_cnn": "#CC79A7"}
MARKER = {"cnn": "o", "esm": "s", "esm_cnn": "D"}
NAME = {"cnn": "CNN (full)", "esm": "ESM-2 MLP", "esm_cnn": "ESM-2 + CNN", "lr": "Logistic regression"}
TEXT = "#333333"
MUTED = "#767676"
GAP = 0.15

# Put each model's AUROC in its own column
def build_wide(path):
    metrics = pd.read_csv(path)
    model_settings = zip(metrics["model"], metrics["setting"])
    metrics["tag"] = [SELECT.get(pair) for pair in model_settings]
    selected_metrics = metrics[metrics["tag"].notna()]
    row_columns = ["peptide", "seed", "dist_norm", "dist_bin", "n", "n_pos"]
    model_scores = selected_metrics.pivot_table(index=row_columns,columns="tag",values="auc")
    model_scores = model_scores.reset_index()
    # A positive gap means CNN scored higher
    # A negative gap means ESM-2 did
    model_scores["gap"] = model_scores["cnn"] - model_scores["esm"]
    # Flag cases where both models scored below chance
    cnn_below_chance = model_scores["cnn"] < 0.5
    esm_below_chance = model_scores["esm"] < 0.5
    model_scores["both_fail"] = cnn_below_chance & esm_below_chance

    return model_scores

# Check how AUROC ranks relate to distance and test-set size
def correlations(wide):
    correlation_rows = []
    for model_tag in ["cnn", "esm", "esm_cnn", "lr"]:
        if model_tag not in wide.columns:
            continue
        model_rows = wide[wide[model_tag].notna()]
        if len(model_rows) < 5:
            continue
        scores = model_rows[model_tag]
        distances = model_rows["dist_norm"]
        test_row_counts = model_rows["n"]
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
def panels_scatter(figure, grid, wide):
    model_tags = [t for t in SCATTER_MODELS
                  if t in wide.columns and wide[t].notna().sum() >= 2]
    axes = []
    for column, model_tag in enumerate(model_tags):
        ax = figure.add_subplot(grid[0, column], sharey=axes[0] if axes else None)
        model_rows = wide[wide[model_tag].notna()]
        distances = model_rows["dist_norm"].to_numpy()
        scores = model_rows[model_tag].to_numpy()

        ax.axhline(0.5, color=MUTED, linestyle="--", linewidth=1, zorder=1)
        ax.scatter(distances, scores, s=11, color=COLOUR[model_tag],
                   linewidth=0, alpha=0.30, marker=MARKER[model_tag], zorder=3)

        slope, intercept = np.polyfit(distances, scores, 1)
        line_distances = np.linspace(distances.min(), distances.max(), 50)
        ax.plot(line_distances, slope * line_distances + intercept,
                color=COLOUR[model_tag], linewidth=1.8, zorder=4)

        rho, p_value = spearmanr(distances, scores)
        ax.set_title(f"{NAME[model_tag]}\n$\\rho$ = {rho:.3f} (p = {p_value:.3f})",
                     fontsize=9, color=TEXT, pad=8)
        ax.margins(0.06)
        if column == 0:
            ax.set_ylabel("Per-Epitope AUROC", fontsize=10, color=TEXT)
        else:
            ax.tick_params(labelleft=False)
        axes.append(ax)

    axes[len(axes) // 2].set_xlabel(
        "Normalized edit distance to nearest training epitope",
        fontsize=9.5, color=TEXT)
    axes[-1].text(1.015, 0.5, "chance", transform=axes[-1].get_yaxis_transform(),
                  color=MUTED, fontsize=8, va="center", ha="left", clip_on=False)
    return axes

# Plot how often CNN and ESM-2 differ in AUROC
def panel_gap(ax, wide):
    score_gaps = wide["gap"]
    ax.axvline(0, color=MUTED, linestyle="--", linewidth=1, zorder=1)
    histogram_edges = np.arange(-0.25, 0.32, 0.025)
    ax.hist(score_gaps, bins=histogram_edges, color=MUTED, edgecolor="white", linewidth=0.8,zorder=3)
    cnn_ahead_count = int((score_gaps > GAP).sum())
    esm_ahead_count = int((score_gaps < -GAP).sum())
    ax.axvline(GAP, color=COLOUR["cnn"], linewidth=1.2, linestyle=":", zorder=4)
    ax.axvline(-GAP, color=COLOUR["esm"], linewidth=1.2, linestyle=":", zorder=4)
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
    # Parse arguments 
    parser = argparse.ArgumentParser(description="Failure and disagreement analysis")
    parser.add_argument("--per-epitope", type=Path, default=Path("results/metrics/per_epitope_with_distance.csv"))
    parser.add_argument("--out-fig", type=Path,default=Path("results/figures/failure_analysis.png"),)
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
    # Show the ESM-2 + CNN score alongside 
    if "esm_cnn" in model_scores.columns:
        report_columns.append("esm_cnn")
    failure_table = both_below_chance[report_columns].round(3)
    failure_table.to_csv(args.out_dir / "table_universal_failures.csv", index=False)

    # Take the eight largest and eight smallest CNN minus ESM-2 gaps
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

    # Draw the panels: one scatter per model on top, disagreement histogram below
    n_panels = max(1, sum(1 for t in SCATTER_MODELS
                          if t in model_scores.columns
                          and model_scores[t].notna().sum() >= 2))
    figure = plt.figure(figsize=(7.2, 5.0))
    grid = figure.add_gridspec(2, n_panels, height_ratios=[1.0, 0.85],
                               hspace=0.55, wspace=0.06)
    scatter_axes = panels_scatter(figure, grid, model_scores)
    gap_ax = figure.add_subplot(grid[1, :])
    panel_gap(gap_ax, model_scores)
    for ax in scatter_axes + [gap_ax]:
        tidy(ax)

    for letter, ax in zip("abcd", scatter_axes + [gap_ax]):
        ax.annotate(letter, xy=(0, 1), xycoords="axes fraction",
                    xytext=(-30 if ax in (scatter_axes[0], gap_ax) else -10, 2),
                    textcoords="offset points", fontsize=11,
                    fontweight="bold", color=TEXT, va="bottom", ha="left")

    # Save the figure
    args.out_fig.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out_fig, dpi=300, bbox_inches="tight", facecolor="white")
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
    print(f"\nwritten: {args.out_fig}, and 4 files in {args.out_dir}")


if __name__ == "__main__":
    main()