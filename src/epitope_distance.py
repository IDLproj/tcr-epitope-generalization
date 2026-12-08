import argparse
from pathlib import Path
import pandas as pd

SPLIT_ROOT = Path("splits/tchard")

# Count the fewest edits needed to turn one peptide into the other.
# We have used levenshtein distance because it is easier to interpret the result. 
# Just as a note, one of our future direction is using a better distance metric like BLOSUM62
# which tell us how much weight each subsitution, additon, deletion, insertion affects the binding ability.  
# We use dynamic programming to this do
def levenshtein(first_peptide, second_peptide):
    if first_peptide == second_peptide:
        return 0
    if len(first_peptide) == 0:
        return len(second_peptide)
    if len(second_peptide) == 0:
        return len(first_peptide)
    previous_row = list(range(len(second_peptide) + 1))
    for row_number, first_letter in enumerate(first_peptide, start=1):
        current_row = [row_number]
        for column_number, second_letter in enumerate(second_peptide, start=1):
            if first_letter == second_letter:
                substitution_cost = 0
            else:
                substitution_cost = 1
            deletion = previous_row[column_number] + 1
            insertion = current_row[column_number - 1] + 1
            match_or_substitution = previous_row[column_number - 1] + substitution_cost
            current_row.append(min(deletion, insertion, match_or_substitution))
        previous_row = current_row

    return previous_row[-1]

# Divide the edit count by the length of the longer peptide so that we can normalize it. 
# Peptides have differnt lengths, so in order to compare them, we need to normalize them to be fair. 
def normalized_levenshtein(first_peptide, second_peptide):
    longer_length = max(len(first_peptide), len(second_peptide))
    if longer_length == 0:
        return 0.0
    edit_count = levenshtein(first_peptide, second_peptide)
    return edit_count / longer_length

# TO see how similar each testing peptide is to train, we have to find the closest version. So we use do that using the 
# functions above (edit distance). 
def nearest_train_distance(test_epitopes, train_epitopes):
    result_rows = []
    for test_epitope in test_epitopes:
        best_match = None
        best_raw_distance = None
        best_normalized_distance = None
        for train_epitope in train_epitopes:
            raw_distance = levenshtein(test_epitope, train_epitope)
            longer_length = max(len(test_epitope), len(train_epitope))
            normalized_distance = raw_distance / longer_length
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
    results = results.sort_values("dist_norm")
    return results.reset_index(drop=True)

# Read the peptide sequences from CSV
def load_epitopes(seed_dir, split):
    csv_path = seed_dir / f"{split}.csv"
    if not csv_path.exists():
        raise SystemExit(f"Missing {csv_path}")
    split_data = pd.read_csv(csv_path)
    peptides = split_data["peptide"].astype(str)
    uppercase_peptides = peptides.str.upper()
    unique_peptides = uppercase_peptides.unique()
    return sorted(unique_peptides)

def main():
    # Parse the arguments 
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
        counts = pd.read_csv(seed_dir / "test_per_epitope.csv")
        count_columns = ["peptide", "n", "n_pos", "n_neg"]
        distance_table = distance_table.merge(counts[count_columns], on="peptide", how="left")
        output_path = args.out / f"nearest_train_seed{seed}.csv"
        distance_table.to_csv(output_path, index=False)
        seed_tables.append(distance_table)
        normalized_distances = distance_table["dist_norm"]
        raw_distances = distance_table["dist_raw"]
        # In addition to saving the information to a CSV, print them as well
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
    # Add this statement so we can ensure the evaluation step is working correctly
    print(f"\n{len(combined_table)} rows written to {args.out}")
    print(f"Distinct epitopes across seeds: {combined_table['peptide'].nunique()}")

if __name__ == "__main__":
    main()