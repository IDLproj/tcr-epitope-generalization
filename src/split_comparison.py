import argparse
import json
from pathlib import Path
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

JSON_MODELS = [
    ("Dual-branch CNN", "full", "cnn_full"),
    ("Dual-branch CNN", "peptide only", "cnn_peptide_only"),
    ("Dual-branch CNN", "receptor only", "cnn_receptor_only"),
    ("ESM-2 MLP", "full", "esm_mlp"),
    ("ESM-2 + CNN", "full", "esm_full"),
]
LR_MODELS = [
    ("Logistic regression", "concat", "preds_lr_concat"),
    ("Logistic regression", "interaction", "preds_lr_interaction"),
    ("Logistic regression", "receptor only", "preds_lr_tcr_only"),
]

def score_from_json(metrics_dir, prefix, tag, seed):
    filename = f"{prefix}_{tag}_seed{seed}.json"
    path = metrics_dir / filename
    if not path.exists():
        return None
    file_contents = path.read_text()
    metrics = json.loads(file_contents)
    auroc = metrics["AUROC"]
    auprc = metrics["AUPRC"]
    return auroc, auprc

def score_from_predictions(lr_dir, stem, tag, seed):
    folder = f"{tag}_seed{seed}"
    filename = f"{stem}.csv"
    path = lr_dir / folder / filename
    if not path.exists():
        return None
    predictions = pd.read_csv(path)
    labels = predictions["binder"]
    scores = predictions["pred"]
    auroc = roc_auc_score(labels, scores)
    auprc = average_precision_score(labels, scores)
    return auroc, auprc

def main():
    parser = argparse.ArgumentParser(description="Random vs epitope-disjoint comparison")
    metrics_dir = Path("results/metrics")
    lr_dir = Path("results/predictions_lr")
    output_path = metrics_dir / "split_comparison.csv"
    parser.add_argument("--metrics-dir", type=Path, default=metrics_dir)
    parser.add_argument("--lr-dir", type=Path, default=lr_dir)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=output_path)
    args = parser.parse_args()

    sources = []
    for name, setting, prefix in JSON_MODELS:
        source = (name, setting, prefix, score_from_json, args.metrics_dir)
        sources.append(source)
    for name, setting, stem in LR_MODELS:
        source = (name, setting, stem, score_from_predictions, args.lr_dir)
        sources.append(source)

    rows = []
    for name, setting, file_key, read_scores, directory in sources:
        random_scores = read_scores(directory, file_key, "RN_random", args.seed)
        disjoint_scores = read_scores(directory, file_key, "RN_hard", args.seed)
        if random_scores is None:
            print(f"  skipping {name} / {setting}: no random run")
            continue
        if disjoint_scores is None:
            print(f"  skipping {name} / {setting}: no epitope-disjoint run")
            continue
        random_auroc, random_auprc = random_scores
        disjoint_auroc, disjoint_auprc = disjoint_scores
        auroc_difference = random_auroc - disjoint_auroc
        row = {
            "model": name,
            "setting": setting,
            "auroc_random": round(random_auroc, 4),
            "auroc_disjoint": round(disjoint_auroc, 4),
            "auroc_difference": round(auroc_difference, 4),
            "auprc_random": round(random_auprc, 4),
            "auprc_disjoint": round(disjoint_auprc, 4),
        }
        rows.append(row)

    table = pd.DataFrame(rows)
    output_folder = args.out.parent
    output_folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(table.to_string(index=False))
    
if __name__ == "__main__":
    main()