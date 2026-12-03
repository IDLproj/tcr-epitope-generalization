import argparse
from pathlib import Path
import pandas as pd

SPLIT_ROOT = Path("splits/tchard")

# Count the fewest edits needed to turn one peptide into the other.
def levenshtein(first_peptide, second_peptide):
    if first_peptide == second_peptide:
        return 0
    if len(first_peptide) == 0:
        return len(second_peptide)
    if len(second_peptide) == 0:
        return len(first_peptide)

    # Set up table for dynamic programming
    previous_row = list(range(len(second_peptide) + 1))

    # Iterate through the first peptide and build the table
    for row_number, first_letter in enumerate(first_peptide, start=1):
        current_row = [row_number]

        for column_number, second_letter in enumerate(second_peptide, start=1):
            if first_letter == second_letter:
                substitution_cost = 0
            else:
                substitution_cost = 1

            # Try deleting, inserting, or keeping/replacing the letter.
            deletion = previous_row[column_number] + 1
            insertion = current_row[column_number - 1] + 1
            match_or_substitution = previous_row[column_number - 1] + substitution_cost

            # Save the best option for this cell in the table by looking at the three possible previous cells.
            current_row.append(min(deletion, insertion, match_or_substitution))

        # The next row only needs the row we just finished.
        previous_row = current_row

    # The last cell in the last row contains the answer.
    return previous_row[-1]

# Divide the edit count by the length of the longer peptide
def normalized_levenshtein(first_peptide, second_peptide):
    longer_length = max(len(first_peptide), len(second_peptide))
    if longer_length == 0:
        return 0.0
    edit_count = levenshtein(first_peptide, second_peptide)
    return edit_count / longer_length

# Find the closest training epitope for each test epitope
def nearest_train_distance(test_epitopes, train_epitopes):
    result_rows = []

    for test_epitope in test_epitopes:
        # Start each search without a match
        best_match = None
        best_raw_distance = None
        best_normalized_distance = None

        for train_epitope in train_epitopes:
            raw_distance = levenshtein(test_epitope, train_epitope)
            longer_length = max(len(test_epitope), len(train_epitope))
            normalized_distance = raw_distance / longer_length

            # Use normalized distance to choose the match
            # If two matches tie, keep the first one
            if ( best_normalized_distance is None or normalized_distance < best_normalized_distance):
                best_match = train_epitope
                best_raw_distance = raw_distance
                best_normalized_distance = normalized_distance

        # Save one row for this test epitope
        result_rows.append({
            "peptide": test_epitope,
            "len": len(test_epitope),
            "nearest_train_epitope": best_match,
            "nearest_train_len": len(best_match),
            "dist_raw": best_raw_distance,
            "dist_norm": best_normalized_distance,
        })

    results = pd.DataFrame(result_rows)

    # Put the closest matches first and renumber the rows
    results = results.sort_values("dist_norm")
    return results.reset_index(drop=True)

# Read the unique peptide sequences from a split CSV
def load_epitopes(seed_dir, split):
    csv_path = seed_dir / f"{split}.csv"

    if not csv_path.exists():
        raise SystemExit(f"Missing {csv_path}")

    split_data = pd.read_csv(csv_path)
    peptides = split_data["peptide"].astype(str)

    # Convert to uppercase before removing duplicates
    uppercase_peptides = peptides.str.upper()
    unique_peptides = uppercase_peptides.unique()
    return sorted(unique_peptides)

def main():
    # Read the command-line options.
    parser = argparse.ArgumentParser(description="Distance from held-out epitopes to nearest training epitope")
    parser.add_argument("--neg-mode", default="RN")
    parser.add_argument("--split-type", default="hard")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--out", type=Path, default=Path("results/distance"))
    args = parser.parse_args()

    # Find the input folder and create the output folder
    split_root = SPLIT_ROOT / args.neg_mode / args.split_type
    args.out.mkdir(parents=True, exist_ok=True)

    seed_tables = []
    for seed in args.seeds:
        seed_dir = split_root / f"seed{seed}"
        train_epitopes = load_epitopes(seed_dir, "train")
        test_epitopes = load_epitopes(seed_dir, "test")
        distance_table = nearest_train_distance(test_epitopes, train_epitopes)
        distance_table["seed"] = seed

        # Add the total, positive, and negative counts for each peptide
        counts = pd.read_csv(seed_dir / "test_per_epitope.csv")
        count_columns = ["peptide", "n", "n_pos", "n_neg"]

        # A left join keeps every row from the distance table
        distance_table = distance_table.merge(counts[count_columns], on="peptide", how="left")

        # Save this seed's results and keep them for the combined file
        output_path = args.out / f"nearest_train_seed{seed}.csv"
        distance_table.to_csv(output_path, index=False)
        seed_tables.append(distance_table)
        normalized_distances = distance_table["dist_norm"]
        raw_distances = distance_table["dist_raw"]

        print(f"\nResults for seed {seed}:")
        print(f"  Compared {len(test_epitopes):,} test epitopes with " + f"{len(train_epitopes):,} training epitopes")
        print("  Edits needed to reach the closest training match")
        print(
            f"    Fewest {raw_distances.min()}, "
            f"median {raw_distances.median():g}, "
            f"most {raw_distances.max()}"
        )
        print("  Edits as a percentage of the longer sequence's length")
        print(
            f"    Lowest {normalized_distances.min():.1%}, "
            f"median {normalized_distances.median():.1%}, "
            f"highest {normalized_distances.max():.1%}"
        )

    # Stack the results from all seeds into one CSV
    combined_table = pd.concat(seed_tables, ignore_index=True)
    combined_path = args.out / "nearest_train_all_seeds.csv"
    combined_table.to_csv(combined_path, index=False)

    print(f"\n{len(combined_table)} rows written to {args.out}")
    print(f"Distinct epitopes across seeds: {combined_table['peptide'].nunique()}")


# Run main() when this file is executed directly.
if __name__ == "__main__":
    main()