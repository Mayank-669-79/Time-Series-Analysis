from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime

import numpy as np
import pandas as pd
import torch

from project_core import (
    ARTIFACTS_DIR, PANEL_PATH, build_feature_panel, evaluate_predictions,
    fit_model, load_config, make_sequence_data, make_synthetic_prices,
    make_loader, scaler_for_cutoff, seed_everything, setup_logging,
    transform_features, save_bundle, FinancialTransformer, _predict_loader,
    require_cuda,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the selected multi-task Transformer using saved tuned values.")
    parser.add_argument("--epochs", type=int, help="Override the configured final training epoch limit.")
    parser.add_argument("--smoke", action="store_true", help="Train one tiny synthetic model on the RTX 3050.")
    return parser.parse_args()


def chronological_split(samples: pd.DataFrame, train_ratio: float, validation_ratio: float):
    dates = np.array(sorted(pd.to_datetime(samples["Date"]).unique()))
    if len(dates) < 100:
        raise ValueError(f"Only {len(dates)} sample dates; need at least 100 for a chronological split.")
    val_start = pd.Timestamp(dates[int(len(dates) * train_ratio)])
    test_start = pd.Timestamp(dates[int(len(dates) * (train_ratio + validation_ratio))])
    anchor = pd.to_datetime(samples["Date"])
    target_date = pd.to_datetime(samples["Target_Date"])
    train = samples.loc[(anchor < val_start) & (target_date < val_start)].copy()
    validation = samples.loc[(anchor >= val_start) & (anchor < test_start) & (target_date < test_start)].copy()
    test = samples.loc[anchor >= test_start].copy()
    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError("A chronological train/validation/test split is empty. Extend the price history.")
    if train["Target_Date"].max() >= validation["Date"].min():
        raise AssertionError("Training target dates were not purged before validation.")
    if validation["Target_Date"].max() >= test["Date"].min():
        raise AssertionError("Validation target dates were not purged before test.")
    return train, validation, test, val_start, test_start


def smoke(config: dict, logger: logging.Logger) -> None:
    smoke_config = dict(config)
    smoke_config["lookback"] = 24
    smoke_config["event_lookback"] = 40
    smoke_config["event_quantile"] = 0.88
    panel = build_feature_panel(make_synthetic_prices(8, 240, int(config["seed"])), smoke_config)
    data = make_sequence_data(panel, smoke_config)
    dates = np.array(sorted(pd.to_datetime(data.samples["Date"]).unique()))
    val_start, val_end = dates[int(len(dates) * 0.64)], dates[int(len(dates) * 0.81)]
    train = data.samples[(data.samples["Date"] < val_start) & (data.samples["Target_Date"] < val_start)].copy()
    val = data.samples[(data.samples["Date"] >= val_start) & (data.samples["Date"] <= val_end) &
                       (data.samples["Target_Date"] <= val_end)].copy()
    scaler = scaler_for_cutoff(data, train["Date"].max())
    params = {"embed_dim": 32, "num_heads": 2, "ff_dim": 64, "num_layers": 1,
              "dropout": 0.1, "learning_rate": 0.001, "batch_size": 16, "weight_decay": 1e-4}
    result = fit_model(data, train, val, scaler, params, smoke_config,
                       max_epochs=1, patience=1, logger=logger)
    device = require_cuda(config.get("require_gpu_name", "RTX 3050"))
    if next(result["model"].parameters()).device.type != "cuda" or device.type != "cuda":
        raise RuntimeError("Smoke training did not run on CUDA.")
    logger.info("Training smoke passed on %s; val AP=%.4f, MAE=%.5f",
                torch.cuda.get_device_name(device), result["val_metrics"]["average_precision"],
                result["val_metrics"]["mae"])


def main() -> int:
    args = parse_args()
    config = load_config()
    logger = setup_logging("nifty500_training")
    device = require_cuda(config.get("require_gpu_name", "RTX 3050"))
    logger.info("Training execution device: %s (%.2f GiB VRAM)", torch.cuda.get_device_name(device),
                torch.cuda.get_device_properties(device).total_memory / 1024**3)
    seed_everything(int(config["seed"]))
    if args.smoke:
        smoke(config, logger)
        return 0
    if not PANEL_PATH.exists():
        raise FileNotFoundError("Feature panel not found. Run 01_preprocess_tune.py first.")
    hp_path = ARTIFACTS_DIR / "best_hyperparameters.json"
    if not hp_path.exists():
        raise FileNotFoundError("Saved tuned values not found. Run 01_preprocess_tune.py first.")
    tuning = json.loads(hp_path.read_text(encoding="utf-8"))
    if tuning.get("pilot_run"):
        raise RuntimeError(
            "The saved hyperparameters came from a pilot ticker subset. Run 01_preprocess_tune.py "
            "without --tickers or --max-tickers to tune the full Nifty 500 universe first."
        )
    completed_trials = int(tuning.get("completed_trials", 0))
    required_trials = int(tuning.get("target_total_trials", config["n_trials"]))
    if completed_trials < required_trials:
        raise RuntimeError(
            f"Tuning is incomplete ({completed_trials}/{required_trials} trials). "
            "Resume 01_preprocess_tune.py before training."
        )
    params = tuning["best_params"]
    panel = pd.read_parquet(PANEL_PATH)
    data = make_sequence_data(panel, config)
    train, validation, test, val_start, test_start = chronological_split(
        data.samples, float(config["train_ratio"]), float(config["validation_ratio"]),
    )
    scaler = scaler_for_cutoff(data, train["Date"].max())
    logger.info("Split: train=%s rows through %s; validation=%s rows from %s; test=%s rows from %s",
                f"{len(train):,}", train["Date"].max().date(), f"{len(validation):,}",
                val_start.date(), f"{len(test):,}", test_start.date())
    logger.info("Train event rate %.3f%%; validation %.3f%%; test %.3f%%",
                100 * train["Target_Event"].mean(), 100 * validation["Target_Event"].mean(),
                100 * test["Target_Event"].mean())
    result = fit_model(
        data, train, validation, scaler, params, config,
        max_epochs=args.epochs or int(config["final_epochs"]),
        patience=int(config["final_patience"]), logger=logger,
    )
    threshold = float(result["val_metrics"]["event_threshold"])
    test_scaled = transform_features(data, scaler)
    test_loader = make_loader(test_scaled, test, data.lookback,
                              int(params["batch_size"]), False, device)
    test_return, test_probability = _predict_loader(
        result["model"], test_loader, device,
        result["return_mean"], result["return_scale"], result["amp"],
    )
    test_metrics = evaluate_predictions(
        test, test_return, test_probability, threshold=threshold,
        target_scale=result["return_scale"],
    )
    predictions = test[["Date", "Target_Date", "Ticker", "Target_Return", "Target_Event"]].copy()
    predictions["Predicted_Return"] = test_return
    predictions["Event_Probability"] = test_probability
    predictions["Event_Threshold"] = threshold
    predictions["Predicted_Event"] = (test_probability >= threshold).astype(int)
    predictions.to_csv(ARTIFACTS_DIR / "test_predictions.csv", index=False)
    save_bundle(
        ARTIFACTS_DIR / "nifty500_transformer.pt", result["model"], params, scaler,
        result["return_mean"], result["return_scale"], threshold, config,
    )
    metrics = {
        "validation": result["val_metrics"],
        "test": test_metrics,
        "split": {
            "train_anchor_end": str(train["Date"].max().date()),
            "validation_start": str(val_start.date()),
            "validation_end": str(validation["Date"].max().date()),
            "test_start": str(test_start.date()),
        },
        "tuned_params": params,
        "model_path": str(ARTIFACTS_DIR / "nifty500_transformer.pt"),
        "gpu": torch.cuda.get_device_name(device),
        "mixed_precision": bool(result["amp"]),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "warning": "Performance on price-derived event proxies does not establish news-event prediction ability.",
    }
    (ARTIFACTS_DIR / "training_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info("Final validation event threshold=%.4f; test AP=%.4f, MAE=%.5f, F1=%.4f",
                threshold, test_metrics["average_precision"], test_metrics["mae"], test_metrics["event_f1"])
    logger.info("Saved GPU-trained model, test predictions, and metrics under %s", ARTIFACTS_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
