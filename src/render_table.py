import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BIN_ORDER = ["near", "mid", "far"]
BIN_HEADS = ["Similar to\ntraining\npeptides", "Moderately\ndifferent", "Most\ndifferent"]
ROWS = [("dual_branch_cnn", "full", "CNN"),
        ("esm2_pooled_mlp", "full", "ESM-2 MLP"),
        ("dual_branch_cnn_esm", "full", "ESM-2 + CNN"),
        ("lr", "concat", "Logistic regression")]

TEXT, MUTED, RULE = "#1A1A1A", "#6B6B6B", "#DCDCDC"
LABEL_W = 2.45
COL_W = 1.85
ROW_H = 0.86
HEAD_H = 1.25
PAD = 0.18

def verdict(row):
    if row.auc_lo > 0.5:
        return "above"
    if row.auc_hi < 0.5:
        return "below"
    return None

def render(ci_path, out_path):
    ci = pd.read_csv(ci_path).set_index(["model", "setting", "dist_bin"])
    n_rows = len(ROWS)
    n_cols = len(BIN_ORDER)
    fig_w = LABEL_W + n_cols * COL_W
    fig_h = HEAD_H + n_rows * ROW_H + PAD * 2
    fig = plt.figure(figsize=(fig_w, fig_h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, fig_w)
    ax.set_ylim(0, fig_h)
    ax.axis("off")

    right_edges = []
    for col in range(n_cols):
        right_edges.append(LABEL_W + (col + 1) * COL_W - 0.14)

    top = fig_h - PAD
    ax.text(0.12, top - HEAD_H + 0.72, "Model", fontsize=13, color=TEXT, fontweight="bold", va="baseline")

    for i, head in enumerate(BIN_HEADS):
        ax.text(right_edges[i], top - 0.30, head, fontsize=13, color=TEXT, fontweight="bold", ha="right", va="top", linespacing=1.35)

    y = top - HEAD_H
    ax.plot([0.12, fig_w - 0.12], [y, y], color=RULE, linewidth=1.0)

    for r, (model, setting, label) in enumerate(ROWS):
        y_top = y - r * ROW_H
        y_mid = y_top - ROW_H / 2
        n_seeds = int(ci.loc[(model, setting, "near"), "n_seeds"])
        run_word = "runs" if n_seeds > 1 else "run"
        ax.text(0.12, y_mid, f"{label}, {n_seeds} {run_word}", fontsize=13, color=TEXT, va="center")

        for c, b in enumerate(BIN_ORDER):
            row = ci.loc[(model, setting, b)]
            sig = verdict(row)
            ax.text(right_edges[c], y_mid + 0.13, f"{row.auc:.3f}", fontsize=14, color=TEXT, ha="right", va="center", fontweight="bold" if sig else "normal")
            ax.text(right_edges[c], y_mid - 0.20, f"[{row.auc_lo:.3f}, {row.auc_hi:.3f}]", fontsize=10, color=MUTED, ha="right", va="center")

        if r < n_rows - 1:
            ax.plot([0.12, fig_w - 0.12], [y_top - ROW_H, y_top - ROW_H], color=RULE, linewidth=1.0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"written: {out_path} and {out_path.with_suffix('.pdf')}")


def main():
    parser = argparse.ArgumentParser(description="Render the distance comparison table as an image")
    parser.add_argument("--ci", type=Path, default=Path("results/metrics/bootstrap_ci_summary.csv"))
    parser.add_argument("--out", type=Path, default=Path("results/figures/table_distance_comparison.png"))
    args = parser.parse_args()

    render(args.ci, args.out)


if __name__ == "__main__":
    main()