import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score
# Find evaluate_by_distance.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_by_distance import BIN_LABELS, find_prediction_files, load_distance

# setting pairs
MAIN = {
    ("dual_branch_cnn", "full"),
    ("esm2_pooled_mlp", "full"),
    ("dual_branch_cnn_esm", "full"),
    ("lr", "concat"),
}

# Calculate AUROC from the ranks of the prediction scores
def fast_auc(y, p):
    positive_count = int(y.sum())
    negative_count = len(y) - positive_count

    # AUROC needs at least one positive and one negative example, so make that check first
    if positive_count == 0 or negative_count == 0:
        return np.nan

    # Rank the scores from lowest to highest, tied scores share an average rank
    score_ranks = rankdata(p)
    positive_rank_sum = score_ranks[y == 1].sum()

    # Subtract the rank sum the positives would have if they all ranked lowest
    lowest_possible_rank_sum = positive_count * (positive_count + 1) / 2
    pair_count = positive_count * negative_count
    return (positive_rank_sum - lowest_possible_rank_sum) / pair_count

# Calculate average precision for a bootstrap sample
def fast_ap(y, p):
    positive_count = int(y.sum())
    if positive_count == 0:
        return np.nan

    # Sort predictions from highest to lowest score
    sorted_positions = np.argsort(-p, kind="mergesort")
    sorted_labels = y[sorted_positions]

    # After each prediction, count how many positives and negatives are there
    positives_so_far = np.cumsum(sorted_labels)
    negatives_so_far = np.cumsum(1 - sorted_labels)

    # Average the precision at the positions where a positive appears
    precision_so_far = positives_so_far / (positives_so_far + negatives_so_far)
    precision_at_positives = precision_so_far[sorted_labels == 1]
    return float(precision_at_positives.sum() / positive_count)

# Get the labels, scores, and row positions for each epitope
def epitope_index(frame):
    labels = frame["binder"].to_numpy()
    scores = frame["pred"].to_numpy()

    # Number the rows from zero so their positions match the NumPy arrays
    numbered_frame = frame.reset_index(drop=True)
    rows_by_peptide = numbered_frame.groupby("peptide").indices
    epitope_rows = [np.asarray(positions) for positions in rows_by_peptide.values()]
    return labels, scores, epitope_rows

# Resample whole epitopes and calculate AUROC and AP each time
def cluster_bootstrap(y, p, idx, n_boot, rng):
    epitope_count = len(idx)
    auc_samples = np.empty(n_boot)
    ap_samples = np.empty(n_boot)

    for sample_number in range(n_boot):
        # Sample epitopes with replacement
        sampled_epitopes = rng.integers(0, epitope_count, size=epitope_count)

        # Prediction each epitope
        sampled_rows = np.concatenate([idx[position] for position in sampled_epitopes])
        sampled_labels = y[sampled_rows]
        sampled_scores = p[sampled_rows]
        auc_samples[sample_number] = fast_auc(sampled_labels, sampled_scores)
        ap_samples[sample_number] = fast_ap(sampled_labels, sampled_scores)

    return auc_samples, ap_samples

# Resample individual prediction rows and calculate AUROC
def row_bootstrap(y, p, n_boot, rng):
    row_count = len(y)
    auc_samples = np.empty(n_boot)

    for sample_number in range(n_boot):
        sampled_rows = rng.integers(0, row_count, size=row_count)
        sampled_labels = y[sampled_rows]
        sampled_scores = p[sampled_rows]
        auc_samples[sample_number] = fast_auc(sampled_labels, sampled_scores)
    return auc_samples

# Get the lower bound, upper bound, and width of a 95% interval
def ci(values, label):
    # Skip bootstrap samples where the metric could not be calculated.
    valid_values = values[~np.isnan(values)]

    if len(valid_values) == 0:
        return {f"{label}_lo": np.nan, f"{label}_hi": np.nan, f"{label}_width": np.nan}

    lower_bound, upper_bound = np.percentile(valid_values, [2.5, 97.5])
    interval_width = upper_bound - lower_bound

    return {f"{label}_lo": round(lower_bound, 4), f"{label}_hi": round(upper_bound, 4), f"{label}_width": round(interval_width, 4)}


def main():
    # Read the command-line options.
    parser = argparse.ArgumentParser(description="Cluster bootstrap CIs over held-out epitopes")
    parser.add_argument("--tag", default="RN_hard")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--all-settings", action="store_true")
    parser.add_argument(
        "--distance",
        type=Path,
        default=Path("results/distance/nearest_train_all_seeds.csv"),
    )
    parser.add_argument("--pred-dir", type=Path, default=Path("results/predictions"))
    parser.add_argument("--lr-dir", type=Path, default=Path("results/predictions_lr"))
    parser.add_argument("--out", type=Path, default=Path("results/metrics"))
    args = parser.parse_args()

    # Find the input files
    rng = np.random.default_rng(args.seed)
    distances = load_distance(args.distance)
    prediction_files = find_prediction_files(args.pred_dir, args.lr_dir, args.tag)

    result_rows = []
    for path, seed in prediction_files:
        predictions = pd.read_csv(path)
        model = predictions["model"].iloc[0]
        setting = predictions["setting"].iloc[0]

        # Use the default model settings unless --all-settings was passed
        if not args.all_settings and (model, setting) not in MAIN:
            continue

        # Attach distances from the same train/test split seed.
        seed_distances = distances[distances["seed"] == seed]
        predictions_with_distances = predictions.merge(seed_distances, on="peptide", how="left")
        print(path.name, flush=True)

        for bin_label in BIN_LABELS + ["overall"]:
            # Use all rows for "overall" and matching rows for each distance bin
            if bin_label == "overall":
                group = predictions_with_distances
            else:
                group = predictions_with_distances[predictions_with_distances["dist_bin"] == bin_label]

            if group.empty:
                continue

            # Calculate the scores on the original group of predictions
            labels, scores, epitope_rows = epitope_index(group)
            entry = {
                "model": model,
                "setting": setting,
                "seed": seed,
                "dist_bin": bin_label,
                "n_epitopes": len(epitope_rows),
                "n": len(labels),
                "auc": round(roc_auc_score(labels, scores), 4),
                "aupr": round(average_precision_score(labels, scores), 4),
            }

            # Resample whole epitopes to estimate uncertainty in AUROC and AP
            cluster_aucs, cluster_aps = cluster_bootstrap(labels, scores, epitope_rows, args.n_boot, rng)
            entry.update(ci(cluster_aucs, "auc_cluster"))
            entry.update(ci(cluster_aps, "aupr_cluster"))

            # For the near bin, also estimate the AUROC interval by sampling rows
            if bin_label == "near":
                row_aucs = row_bootstrap(labels, scores, args.n_boot, rng)
                entry.update(ci(row_aucs, "auc_row"))
            else:
                entry.update({
                    "auc_row_lo": np.nan,
                    "auc_row_hi": np.nan,
                    "auc_row_width": np.nan,
                })

            result_rows.append(entry)

    # Save the scores and confidence intervals for each split seed
    per_seed = pd.DataFrame(result_rows)
    args.out.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(args.out / "bootstrap_ci_per_seed.csv", index=False)

    # Average the scores and interval bounds across seeds
    summary_groups = per_seed.groupby(["model", "setting", "dist_bin"], observed=True)
    summary = summary_groups.agg(
        n_seeds=("seed", "nunique"),
        n_epitopes=("n_epitopes", "mean"),
        auc=("auc", "mean"),
        auc_lo=("auc_cluster_lo", "mean"),
        auc_hi=("auc_cluster_hi", "mean"),
        aupr=("aupr", "mean"),
        aupr_lo=("aupr_cluster_lo", "mean"),
        aupr_hi=("aupr_cluster_hi", "mean"),
        cluster_w=("auc_cluster_width", "mean"),
        row_w=("auc_row_width", "mean"),
    )
    summary = summary.reset_index()
    summary = summary.round(4)
    summary.to_csv(args.out / "bootstrap_ci_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()