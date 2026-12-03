import argparse
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd

# find evaluation.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluation import evaluate_metrics, validate

# The breakdown is:
# Near - 0 to 0.25
# mid - 0.25 to 0.50
# far - 0.50 to 1.0
BIN_EDGES = [0.0, 0.25, 0.50, 1.0]
BIN_LABELS = ["near", "mid", "far"]

# Set the limits. A group needs at least 200 rows, including at least 20 of each class.
MIN_ROWS = 200
MIN_POS = 20

# Get the seed number 
SEED_PATTERN = re.compile(r"seed(\d+)")

# Find prediction CSVs and pair each one with its seed number
def find_prediction_files(pred_dir, lr_dir, tag):
    prediction_files = []

    # Sort by seed number 
    regular_files = sorted(Path(pred_dir).glob(f"*{tag}*.csv"))

    for path in regular_files:
        seed_match = SEED_PATTERN.search(path.stem)
        if seed_match:
            seed = int(seed_match.group(1))
            prediction_files.append((path, seed))

    # Sort by seed number for lr
    lr_folders = sorted(Path(lr_dir).glob(f"*{tag}*"))

    # For each folder, find the seed number and then find all CSVs in that folder
    for seed_dir in lr_folders:
        if not seed_dir.is_dir():
            continue

        seed_match = SEED_PATTERN.search(seed_dir.name)
        if not seed_match:
            continue

        seed = int(seed_match.group(1))
        for path in sorted(seed_dir.glob("*.csv")):
            prediction_files.append((path, seed))

    return prediction_files

# Read the distance CSV and assign each epitope to a distance bin
def load_distance(path):
    distances = pd.read_csv(path)
    distances = distances.dropna(subset=["peptide"])

    # Use the normalized distance to assign near, mid, or far
    distances["dist_bin"] = pd.cut(
        distances["dist_norm"],
        bins=BIN_EDGES,
        labels=BIN_LABELS,
        include_lowest=True,
    )

    columns_to_keep = ["peptide", "seed", "dist_raw", "dist_norm", "dist_bin"]
    return distances[columns_to_keep]

# Calculate metrics 
def guarded_metrics(frame):
    # Count the total rows and the number of positive and negative labels
    row_count = len(frame)
    positive_count = int(frame["binder"].sum())
    negative_count = row_count - positive_count

    # Check if there are enough rows and positive/negative labels to calculate metrics
    too_few_rows = row_count < MIN_ROWS
    too_few_positives = positive_count < MIN_POS
    too_few_negatives = negative_count < MIN_POS

    # If any of the checks fail, return NaN for the metrics. Otherwise, calculate the metrics
    if too_few_rows or too_few_positives or too_few_negatives:
        metrics = {"auc": np.nan, "auc01": np.nan, "aupr": np.nan}
    else:
        true_labels = frame["binder"].values
        prediction_scores = frame["pred"].values
        metrics = evaluate_metrics(true_labels, prediction_scores)

    # Record the countsß
    metrics["n"] = row_count
    metrics["n_pos"] = positive_count
    metrics["n_epitopes"] = frame["peptide"].nunique()
    return metrics

# Score one prediction file overall, by distance bin, and by epitope
def score_file(path, seed, dist):
    # Read the prediction file
    predictions = pd.read_csv(path)
    validate(predictions)

    # Each seed has its own distances. Use the ones for this file's seed
    seed_distances = dist[dist["seed"] == seed]

    # Join by peptide. A left join keeps every prediction row
    predictions_with_distances = predictions.merge(seed_distances, on="peptide", how="left")

    # Count prediction rows that could not be assigned to a distance bin
    unmatched_count = predictions_with_distances["dist_bin"].isna().sum()
    if unmatched_count:
        total_rows = len(predictions_with_distances)
        print(f"  warning: {unmatched_count:,} of {total_rows:,} rows had no distance match")

    # The first row supplies the model and setting for this file
    model = predictions["model"].iloc[0]
    setting = predictions["setting"].iloc[0]

    # Score all predictions together, including rows without a distance bin
    overall_metrics = guarded_metrics(predictions_with_distances)
    overall_metrics.update({
        "model": model,
        "setting": setting,
        "seed": seed,
        "dist_bin": "overall",
        "file": path.name,
    })
    rows_by_bin = [overall_metrics]

    # Score each distance bin that contains predictions
    for bin_label in BIN_LABELS:
        bin_rows = predictions_with_distances[predictions_with_distances["dist_bin"] == bin_label]

        if bin_rows.empty:
            continue
        bin_metrics = guarded_metrics(bin_rows)
        bin_metrics.update({
            "model": model,
            "setting": setting,
            "seed": seed,
            "dist_bin": bin_label,
            "file": path.name,
        })
        rows_by_bin.append(bin_metrics)

    # Group predictions by peptide and score one epitope at a time
    rows_by_epitope = []
    for peptide, peptide_rows in predictions_with_distances.groupby("peptide"):
        epitope_metrics = guarded_metrics(peptide_rows)
        epitope_metrics.update({
            "peptide": peptide,
            "model": model,
            "setting": setting,
            "seed": seed,
            "dist_norm": peptide_rows["dist_norm"].iloc[0],
            "dist_bin": peptide_rows["dist_bin"].iloc[0],
        })
        rows_by_epitope.append(epitope_metrics)

    return rows_by_bin, rows_by_epitope


def main():
    # Read the options passed on the command line
    parser = argparse.ArgumentParser(description="AUROC and AUPRC by epitope-distance bin")
    parser.add_argument("--tag", default="RN_hard")
    parser.add_argument(
        "--distance",
        type=Path,
        default=Path("results/distance/nearest_train_all_seeds.csv"),
    )
    parser.add_argument("--pred-dir", type=Path, default=Path("results/predictions"))
    parser.add_argument("--lr-dir", type=Path, default=Path("results/predictions_lr"))
    parser.add_argument("--out", type=Path, default=Path("results/metrics"))
    args = parser.parse_args()

    # Load the distances and find prediction files for the requested tag
    distances = load_distance(args.distance)
    prediction_files = find_prediction_files(args.pred_dir, args.lr_dir, args.tag)
    if not prediction_files:
        raise SystemExit(f"No prediction files matching {args.tag}")

    # Count the number of seeds in the distance file and print a summary
    distance_seed_count = distances["seed"].nunique()
    print(
        f"{len(prediction_files)} prediction files, "
        f"{distance_seed_count} seeds of distances\n"
    )

    # Collect the results from every prediction file
    all_rows_by_bin = []
    all_rows_by_epitope = []
    for path, seed in prediction_files:
        print(f"{path.name}  (seed {seed})")
        rows_by_bin, rows_by_epitope = score_file(path, seed, distances)
        all_rows_by_bin.extend(rows_by_bin)
        all_rows_by_epitope.extend(rows_by_epitope)

    by_seed = pd.DataFrame(all_rows_by_bin)
    per_epitope = pd.DataFrame(all_rows_by_epitope)

    # Group together rows for the same model, setting, and distance bin
    summary_groups = by_seed.groupby(["model", "setting", "dist_bin"], observed=True)

    # Summarize the scores and counts within each group
    summary = summary_groups.agg(
        auc_mean=("auc", "mean"),
        auc_std=("auc", "std"),
        aupr_mean=("aupr", "mean"),
        aupr_std=("aupr", "std"),
        n_seeds=("seed", "nunique"),
        rows_per_seed=("n", "mean"),
        epitopes_per_seed=("n_epitopes", "mean"),
    )

    # Put the group labels back into columns and round the summary values
    summary = summary.reset_index()
    summary = summary.round(4)

    # Save the three tables
    args.out.mkdir(parents=True, exist_ok=True)
    by_seed.to_csv(args.out / "by_distance_per_seed.csv", index=False)
    summary.to_csv(args.out / "by_distance_summary.csv", index=False)
    per_epitope.to_csv(args.out / "per_epitope_with_distance.csv", index=False)

    # Print the summary in the terminal
    print(summary.to_string(index=False))
    print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()