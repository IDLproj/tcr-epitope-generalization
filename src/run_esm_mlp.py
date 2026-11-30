"""
Runner for the mean-pooled ESM-2 classifier.

Deliberately thin: it reuses run_cnn's config loading, seeding, device
selection, data loading, learning-curve plot, prediction writer and metric
calculation, and src.cnn's train_model/predict. So ESM predictions land in
exactly the same standardized format as LR and CNN, which is what the
downstream evaluation and epitope-distance analysis consume.

    python -m src.run_esm_mlp --config configs/esm_mlp_RN_hard_seed0.yaml
"""

import argparse
import json
from pathlib import Path

from torch.utils.data import DataLoader

from src.cnn import train_model, predict
from src.esm_features import load_cache
from src.esm_mlp import ESMPooledClassifier, ESMPooledDataset
from src.run_cnn import (
    SETTING_NAMES,
    evaluate_cnn,
    get_device,
    load_config,
    load_data,
    save_learning_curve,
    save_predictions,
    set_seed,
)


def make_dataloaders(train_df, val_df, test_df, batch_size, cache, esm_dim):
    datasets = [
        ESMPooledDataset(df, cache, esm_dim)
        for df in (train_df, val_df, test_df)
    ]

    return (
        DataLoader(datasets[0], batch_size=batch_size, shuffle=True),
        DataLoader(datasets[1], batch_size=batch_size, shuffle=False),
        DataLoader(datasets[2], batch_size=batch_size, shuffle=False),
    )


def main():
    parser = argparse.ArgumentParser(
        description="Train the mean-pooled ESM-2 classifier"
    )
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(config["training"]["seed"])
    device = get_device()

    train_df, val_df, test_df = load_data(config)

    cache_path = config["data"]["esm_cache"]
    cache, esm_dim = load_cache(cache_path)
    print(f"ESM cache: {len(cache)} sequences, dim={esm_dim} ({cache_path})")

    train_loader, val_loader, test_loader = make_dataloaders(
        train_df,
        val_df,
        test_df,
        batch_size=config["training"]["batch_size"],
        cache=cache,
        esm_dim=esm_dim,
    )

    model_config = dict(config["model"])
    model_config["esm_dim"] = esm_dim
    model = ESMPooledClassifier(**model_config)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"ESM classifier: head={model.head} ablate={model.ablate} "
        f"{n_params:,} trainable params"
    )

    model, history = train_model(
        model,
        train_loader,
        val_loader,
        epochs=config["training"]["epochs"],
        learning_rate=config["training"]["learning_rate"],
        device=device,
        patience=config["training"]["patience"],
        weight_decay=config["training"].get("weight_decay", 0.0),
    )

    checkpoint = config["output"]["checkpoint"]
    Path(checkpoint).parent.mkdir(parents=True, exist_ok=True)
    import torch
    torch.save(model.state_dict(), checkpoint)
    print(f"Saved checkpoint: {checkpoint}")

    save_learning_curve(history, config["output"]["learning_curve"])

    probabilities = predict(model, test_loader, device=device)

    #model_name separates ESM rows from LR/CNN when evaluation groups by
    #(model, setting); the head is in the name so the task-67 comparison
    #shows up as two distinct models
    model_name = config["output"].get(
        "model_name", f"esm2_pooled_{model.head}"
    )

    predictions_df = save_predictions(
        test_df,
        probabilities,
        config["output"]["predictions"],
        setting=SETTING_NAMES[config["model"].get("ablate")],
        model_name=model_name,
    )

    metrics = evaluate_cnn(
        labels=test_df["binder"].to_numpy(),
        predictions=probabilities,
    )

    print("\nESM Test Results")
    print("-----------------------------------")
    for key, value in metrics.items():
        print(f"{key}: {value:.3f}")

    metrics_path = config["output"]["metrics"]
    Path(metrics_path).parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w") as handle:
        json.dump(metrics, handle, indent=2)
    print(f"\nSaved metrics to {metrics_path}")

    print("\nPrediction preview:")
    print(predictions_df.head())

    print("\nESM pipeline completed successfully!")


if __name__ == "__main__":
    main()
