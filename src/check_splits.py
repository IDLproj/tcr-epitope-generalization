from pathlib import Path
import pandas as pd

# To run: python src/check_splits.py
# This file checks four things:
#   1. the rows are not abmigious
#   2. which negative scheme each split holds
#   3. the splits really are epitope-disjoint
#   4. how many test epitopes we get

# Set up gloabal variables
NOT_AA = "[^ACDEFGHIKLMNPQRSTVWY]"
SPLIT_NAMES = ["train", "val", "test"]
MAXLEN_PEP = 16
MINLEN_B3 = 9
MAXLEN_B3 = 23
REPORT_FILENAME = "tchard_split_summary.txt"

OUT = []
def say(line=""):
    print(line)
    OUT.append(line)
def row(label, value):
    say("  " + str(label).ljust(32) + str(value))

# Loading splits from CSV files
def load(seed_dir, name):
    full = seed_dir / (name + "_full.csv")
    if full.exists():
        return pd.read_csv(full, low_memory=False)
    return pd.read_csv(seed_dir / (name + ".csv"), low_memory=False)

def seed_dirs_in(folder):
    found = []
    for child in sorted(folder.iterdir()):
        if child.is_dir() and child.name.startswith("seed"):
            found.append(child)
    return found

# Combine the splits so that we can see if there are any duplicates across splits
def check_cleaning(splits):
    say("\nCLEANING (all should be 0)")
    data = pd.concat(splits.values(), ignore_index=True)
    bad_peptide = data["peptide"].str.contains(NOT_AA, regex=True)
    bad_b3 = data["B3"].str.contains(NOT_AA, regex=True)
    row("rows with bad residues", int((bad_peptide | bad_b3).sum()))
    labels_per_pair = data.groupby(["peptide", "B3"])["binder"].nunique()
    row("pairs with conflicting labels", int((labels_per_pair > 1).sum()))
    distinct = len(data[["peptide", "B3", "binder"]].drop_duplicates())
    row("duplicate rows", len(data) - distinct)
    too_long = data["peptide"].str.len() > MAXLEN_PEP
    b3_len = data["B3"].str.len()
    bad_b3_len = (b3_len < MINLEN_B3) | (b3_len > MAXLEN_B3)
    row("rows outside length limits", int((too_long | bad_b3_len).sum()))
    row("repeated row_id", len(data) - data["row_id"].nunique())

# Find the number of negative binders (those are RA and NA) across the splits 
def check_negatives(splits):
    say("\nNEGATIVES AND POSITIVES PER SPLIT")
    for name in SPLIT_NAMES:
        data = splits[name]
        negatives = data[data["binder"] == 0]
        text = (f"{int(data['binder'].sum()):,}" + " pos (" + f"{data['binder'].mean():.0%}" + "), " + f"{len(negatives):,}" + " neg")
        if "negative.source" in data.columns and len(negatives) > 0:
            counts = negatives["negative.source"].value_counts()
            for source in counts.index:
                text = (text + "  " + str(source) + " " + f"{counts[source] / len(negatives):.0%}")
        row(name, text)

# We want to see if there is any overlap between train and test data for the epitopes and the cdr3 beta. 
# this is really important for hard splits since we dont want any epitopes to overlap between the test and training data set
def check_overlap(splits, split_type):
    say("\nOVERLAP WITH TRAIN")
    train_epitopes = set(splits["train"]["peptide"])
    train_b3 = set(splits["train"]["B3"])
    for name in ["val", "test"]:
        epitopes = set(splits[name]["peptide"])
        b3 = set(splits[name]["B3"])
        shared_epitopes = len(train_epitopes & epitopes)
        shared_b3 = len(train_b3 & b3)
        row(name, str(shared_epitopes) + " of " + str(len(epitopes)) + " epitopes shared, " + f"{shared_b3 / len(b3):.0%}" + " of B3 shared")
    if split_type == "hard" and len(train_epitopes & set(splits["test"]["peptide"])) > 0:
        say("  EPITOPE LEAK - the hard split is not disjoint")

# We also dont want any duplicate rows across test and train. Since that will make our model's acruaccy incorrect since it has 
# already seen the data. So this function tracks how many duplicates are there. 
def check_seeds(seed_dirs):
    say("\nTEST EPITOPES PER SEED")
    everything = set()
    total = 0
    for seed_dir in seed_dirs:
        epitopes = set(load(seed_dir, "test")["peptide"])
        everything = everything | epitopes
        total = total + len(epitopes)
        row(seed_dir.name, len(epitopes))
    row("total points for the plot", total)
    row("distinct epitopes used", len(everything))

# We want to see if RN, NA, and full have the same epitopes in their test splits. If they test on different epitopes, that coud 
# also affect the model scores. So this function checks how many test epitopes the modes share using the first hardsplit seed from each mode.
def compare_modes(root):
    say("\nCHECK IF THE SPLITS HOLD THE SAME EPITOPES")
    test_sets = {}
    for mode in ["RN", "NA", "full"]:
        folder = root / mode / "hard"
        if folder.exists() and len(seed_dirs_in(folder)) > 0:
            seed0 = seed_dirs_in(folder)[0]
            test_sets[mode] = set(load(seed0, "test")["peptide"])
    modes = sorted(test_sets.keys())
    if len(modes) < 2:
        say("  need at least two modes generated to compare")
        return
    for i in range(len(modes)):
        for j in range(i + 1, len(modes)):
            a = test_sets[modes[i]]
            b = test_sets[modes[j]]
            row(modes[i] + " vs " + modes[j],
                str(len(a & b)) + " shared of " + str(len(a | b)))
    say("\n  Low overlap means an RN vs NA score gap is partly a")
    say("  different test set, not only different negatives.")


def main():
    root = Path("splits/tchard")
    if not root.exists():
        raise SystemExit("No splits found at " + str(root))
    OUT.clear()

    for mode_dir in sorted(root.iterdir()):
        if not mode_dir.is_dir():
            continue
        for type_dir in sorted(mode_dir.iterdir()):
            if not type_dir.is_dir():
                continue
            seed_dirs = seed_dirs_in(type_dir)
            if len(seed_dirs) == 0:
                continue
            say(str(type_dir))
            splits = {}
            for name in SPLIT_NAMES:
                splits[name] = load(seed_dirs[0], name)
            check_cleaning(splits)
            check_negatives(splits)
            check_overlap(splits, type_dir.name)
            check_seeds(seed_dirs)
    compare_modes(root)
    report_path = Path("reports") / REPORT_FILENAME
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(OUT) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()