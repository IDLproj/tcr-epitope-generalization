from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from baseline_lr import SETTINGS, coefficient_table, fit_and_predict
from sklearn.metrics import roc_auc_score, average_precision_score

SPLIT_DIR = Path("splits")
PRED_DIR = Path("results/predictions_lr")

# Finds out where to read the splits from. Since we are working with Tcard and NetTCR, we need to specify 
# what data we are working with. The way we would differentiate it is if a seed was given to us, then it 
# would mean we are using Tchard. Otherwise we can assume we are refering to NetTCR. 
def resolve_paths(args):
    if args.seed is None:
        split_dir = SPLIT_DIR
        out_dir = PRED_DIR / "nettcr"
    else:
        split_dir = SPLIT_DIR / "tchard" / args.neg_mode / args.split_type / f"seed{args.seed}"
        out_dir = PRED_DIR / f"{args.neg_mode}_{args.split_type}_seed{args.seed}"
    if args.split_dir:
        split_dir = Path(args.split_dir)
    if args.out_dir:
        out_dir = Path(args.out_dir)

    return split_dir, out_dir


# Below is how to run this file
# NetTCR split, 3 settings: python src/run_lr.py
# NetTCR split, 1 setting: python src/run_lr.py --settings concat
# TChard split, seed 0: python src/run_lr.py --seed 0
# TChard random split: python src/run_lr.py --split-type random --seed 0
def main() -> None:
    # Parse command line arguments
    ap = argparse.ArgumentParser()
    ap.add_argument("--neg-mode", default="RN", help="TChard negative mode, e.g. RN or NA")
    ap.add_argument("--split-type", default="hard", help="TChard split type, e.g. hard or random")
    ap.add_argument("--seed", type=int, default=None, help="TChard seed, leave out for the NetTCR split")
    ap.add_argument("--split-dir", default=None, help="read splits from here instead")
    ap.add_argument("--out-dir", default=None, help="write predictions here instead")
    ap.add_argument("--settings", nargs="*", default=list(SETTINGS))
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--coefs", action="store_true", help="print top coefficients")
    ap.add_argument("--top", type=int, default=20, help="how many coefficients to print with --coefs")
    args = ap.parse_args()

    # Load the train and test splits and print a summary so we know the data set is 
    # the correct version 
    split_dir, out_dir = resolve_paths(args)
    train = pd.read_csv(split_dir / "train.csv")
    test = pd.read_csv(split_dir / "test.csv")
    print(f"Train has:{len(train)} rows\n")
    print(f"Test has:{len(test)} rows\n")

    # Create the output directory 
    out_dir.mkdir(parents=True, exist_ok=True)

    # Run the logistic regression model for each setting
    for setting in args.settings:
        preds = fit_and_predict(train, test, setting=setting, C=args.C)
        path = out_dir / f"preds_lr_{setting}.csv"
        preds.to_csv(path, index=False)
        # Evaluation step 
        labels = preds["binder"]
        scores = preds["pred"]
        auroc = roc_auc_score(labels, scores)
        auc01 = roc_auc_score(labels, scores, max_fpr=0.1)
        auprc = average_precision_score(labels, scores)
        print("Setting metrics:" + setting + "\n")
        print("auc   =", round(auroc, 4))
        print("auc01 =", round(auc01, 4))
        print("aupr  =", round(auprc, 4))
        if args.coefs:
            coefs = coefficient_table(train, setting=setting, C=args.C, top=args.top)
            print(coefs.to_string(index=False))

if __name__ == "__main__":
    main()