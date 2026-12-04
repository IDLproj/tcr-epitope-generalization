import json
from pathlib import Path
from statistics import mean, stdev
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

METRICS_DIR = Path("results/metrics")
OUTPUT_PATH = Path("results/figures/tcr_input_ablation.png")

def main():
    settings = ["Both inputs", "Peptide only", "Receptor only"]
    # One file prefix per setting, in the order above. None = not run for this model.
    models = [
        (
            "CNN",
            ["cnn_full", "cnn_peptide_only", "cnn_receptor_only"],
            "#006CA8",
            "o",
            -0.18,
        ),
        (
            "ESM-2 MLP",
            ["esm_mlp", "esm_mlp_peptide_only", "esm_mlp_receptor_only"],
            "#A35600",
            "s",
            0.0,
        ),
        (
            "ESM-2 + CNN",
            ["esm_full", None, None],
            "#A8397F",
            "D",
            0.18,
        ),
    ]

    # Set up the figure and leave room for the title, legend, and note.
    figure, ax = plt.subplots(figsize=(8.5, 5.0), dpi=200)
    figure.subplots_adjust(left=0.21, right=0.94, bottom=0.27, top=0.76)

    figure.text(
        0.075, 0.92, "TCR binding prediction by model input",
        fontsize=19, fontweight="bold", color="#182A38",
    )
    figure.text(
        0.075, 0.855, "TChard RN/hard test set",
        fontsize=11, color="#4D6574",
    )

    # An AUROC of 0.50 is the chance benchmark.
    ax.axvline(0.50, color="#687987", linestyle="--", linewidth=1.35)
    ax.text(
        0.50, 1.03, "Chance (0.50)",
        transform=ax.get_xaxis_transform(),
        ha="center", va="bottom", color="#516471", fontsize=9,
    )

    for model_name, file_prefixes, colour, marker, offset in models:
        mean_scores = []
        standard_deviations = []
        y_positions = []
        seed_counts = []

        for row_number, prefix in enumerate(file_prefixes):
            if prefix is None:
                continue

            # Read one AUROC score from every saved seed of this run.
            metric_paths = sorted(METRICS_DIR.glob(f"{prefix}_RN_hard_seed*.json"))
            if not metric_paths:
                print(f"  skipping {model_name} / {settings[row_number]}: no {prefix}_RN_hard_seed*.json")
                continue

            seed_scores = []
            for metrics_path in metric_paths:
                metrics = json.loads(metrics_path.read_text())
                for key in ("auroc", "auc", "AUROC"):
                    if key in metrics:
                        seed_scores.append(metrics[key])
                        break
                else:
                    raise KeyError(f"No AUROC score found in {metrics_path}")

            mean_scores.append(mean(seed_scores))
            # A single seed has no spread, so draw it without an error bar.
            standard_deviations.append(stdev(seed_scores) if len(seed_scores) > 1 else 0.0)
            # Shift the models slightly so their markers sit on separate lines.
            y_positions.append(row_number + offset)
            seed_counts.append(len(seed_scores))

        if not mean_scores:
            continue

        label = model_name
        if max(seed_counts) == 1:
            label = f"{model_name} (1 seed)"

        ax.errorbar(
            mean_scores,
            y_positions,
            xerr=standard_deviations,
            color=colour,
            fmt=marker,
            capsize=3.2,
            markersize=7.5,
            elinewidth=1.5,
            label=label,
        )

    # Put "Both inputs" at the top and format the axes.
    ax.set_yticks(range(len(settings)), settings, fontsize=11)
    ax.set_ylim(2.48, -0.5)
    ax.set_xlim(0.40, 0.59)
    ax.set_xticks([0.40, 0.45, 0.50, 0.55])
    ax.set_xlabel("Test AUROC", fontsize=11, labelpad=8)
    ax.tick_params(length=0, colors="#263D4C", pad=6)

    for side in ["top", "right", "left", "bottom"]:
        ax.spines[side].set_visible(False)

    ax.grid(axis="x", alpha=0.24)
    ax.set_axisbelow(True)

    # Add the legend and explain what the bars represent.
    handles, labels = ax.get_legend_handles_labels()
    figure.legend(
        handles, labels,
        loc="lower left", bbox_to_anchor=(0.066, 0.065),
        ncol=len(labels), frameon=False, fontsize=10,
    )
    figure.text(
        0.075, 0.035,
        "Points show means across five seeds (ESM-2 + CNN: one seed, full inputs only). "
        "Bars show ±1 standard deviation.",
        fontsize=9.5, color="#4D6574",
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_PATH, facecolor="white")
    plt.close(figure)
    print(f"Saved {OUTPUT_PATH}")


if __name__ == "__main__":
    main()