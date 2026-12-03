from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from event_core import (
    ARTIFACTS_DIR, TARGET_HORIZON, evaluate_model, load_config, load_event_dataset,
    outer_split, require_gpu, run_device_summary, save_bundle, setup_logging,
    train_model,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit the tuned event-return Transformer on the chronological 70% training period."
    )
    parser.add_argument("--epochs", type=int, help="Override the best trial's epoch count.")
    return parser.parse_args()


def naive_predictions(data, train_idx: np.ndarray, test_idx: np.ndarray) -> tuple[np.ndarray, int]:
    frame = data.sample_frame
    train = frame.iloc[train_idx]
    test = frame.iloc[test_idx]
    global_median = float(np.median(data.targets[train_idx]))
    by_asset = train.assign(_target=data.targets[train_idx]).groupby("instrument")["_target"].median().to_dict()
    by_pair = train.assign(_target=data.targets[train_idx]).groupby(
        ["instrument", "category_group"]
    )["_target"].median().to_dict()
    values = []
    fallbacks = 0
    for _, row in test.iterrows():
        key = (row["instrument"], row["category_group"])
        if key in by_pair:
            values.append(float(by_pair[key]))
        elif row["instrument"] in by_asset:
            values.append(float(by_asset[row["instrument"]]))
            fallbacks += 1
        else:
            values.append(global_median)
            fallbacks += 1
    return np.asarray(values, dtype=np.float32), fallbacks


def main() -> int:
    args = parse_args()
    config = load_config()
    logger = setup_logging("nifty50_event_training")
    device = require_gpu(config)
    dataset = load_event_dataset()
    best_path = ARTIFACTS_DIR / "best_hyperparameters.json"
    if not best_path.exists():
        raise FileNotFoundError("Tuned parameters not found. Run 01_preprocess_tune.py first.")
    best = json.loads(best_path.read_text(encoding="utf-8"))
    train_idx, test_idx, test_start, unique_dates = outer_split(
        dataset, float(config["train_ratio"])
    )
    expected_split = best.get("test_start_date")
    if expected_split and expected_split != test_start.date().isoformat():
        raise RuntimeError(
            "The saved tuning configuration was made for a different event/price panel. "
            "Run 01_preprocess_tune.py again so the test boundary and tuned settings match."
        )
    params = best["best_params"]
    epochs = max(1, int(args.epochs or best.get("best_epochs", config["final_epochs_cap"])))
    epochs = min(epochs, int(config["final_epochs_cap"]))
    logger.info(
        "Final fit on %d event-stock samples through %s; untouched test begins %s; "
        "GPU=%s, AMP=%s, epochs=%d.",
        len(train_idx), max(dataset.event_dates[train_idx].tolist()), test_start.date().isoformat(),
        torch.cuda.get_device_name(device),
        "bfloat16" if torch.cuda.is_bf16_supported() else "float16", epochs,
    )
    torch.manual_seed(int(config["seed"]))
    torch.cuda.manual_seed_all(int(config["seed"]))
    result = train_model(
        dataset, train_idx, None, params, config, device, logger,
        max_epochs=epochs, patience=epochs, log_epochs=True,
    )
    metrics, predictions = evaluate_model(
        result["model"], dataset, test_idx, result["feature_mean"], result["feature_std"], device
    )
    baseline, baseline_fallbacks = naive_predictions(dataset, train_idx, test_idx)
    actual = dataset.targets[test_idx]
    baseline_metrics = {
        "mae": float(np.mean(np.abs(actual - baseline))),
        "rmse": float(np.sqrt(np.mean((actual - baseline) ** 2))),
        "direction_hit_rate": float(np.mean((baseline >= 0) == (actual >= 0))),
        "fallback_rows": baseline_fallbacks,
    }

    test_frame = dataset.sample_frame.iloc[test_idx].copy().reset_index(drop=True)
    test_frame["Actual_Return_5_Session_Pct"] = 100.0 * actual
    test_frame["Predicted_Return_5_Session_Pct"] = 100.0 * predictions
    test_frame["Naive_Training_Median_Return_Pct"] = 100.0 * baseline
    test_frame["Direction_Correct"] = (
        (predictions >= 0) == (actual >= 0)
    )
    test_frame.to_csv(ARTIFACTS_DIR / "test_event_stock_predictions.csv", index=False)
    pd.DataFrame(result["history"]).to_csv(ARTIFACTS_DIR / "training_history.csv", index=False)

    support = dataset.sample_frame.iloc[train_idx].groupby(
        ["instrument", "category_group"]
    ).size()
    training_support = {f"{asset}|{group}": int(count) for (asset, group), count in support.items()}
    validation_metrics = best.get("validation_metrics", {})
    quantiles = best.get("validation_residual_quantiles", {})
    metadata = {
        "training_date_range": [
            min(dataset.event_dates[train_idx].tolist()), max(dataset.event_dates[train_idx].tolist())
        ],
        "test_date_range": [
            min(dataset.event_dates[test_idx].tolist()), max(dataset.event_dates[test_idx].tolist())
        ],
        "test_start_date": test_start.date().isoformat(),
        "train_ratio": float(config["train_ratio"]),
        "test_event_date_count": len(set(dataset.event_dates[test_idx])),
        "train_event_date_count": len(set(dataset.event_dates[train_idx])),
        "training_support": training_support,
        "validation_rmse": float(validation_metrics.get("rmse") or 0.05),
        "residual_q05": float(quantiles.get("q05") or -0.05),
        "residual_q95": float(quantiles.get("q95") or 0.05),
        "best_tuning_study": best.get("study_name"),
        "gpu": run_device_summary(device),
        "label": "Observed five-session post-event price return",
    }
    model_path = ARTIFACTS_DIR / "nifty50_event_transformer.pt"
    save_bundle(
        model_path, result["model"], dataset, params,
        result["feature_mean"], result["feature_std"], metadata,
    )
    report = {
        "test_metrics": metrics,
        "naive_training_median_baseline": baseline_metrics,
        "model_minus_baseline_mae_fraction": metrics["mae"] - baseline_metrics["mae"],
        "best_parameters": params,
        "epochs_used": epochs,
        "test_split_date": test_start.date().isoformat(),
        "unique_usable_event_dates": len(unique_dates),
        "gpu": metadata["gpu"],
        "interpretation": (
            "Returns are regression targets. There is no classification accuracy score for "
            "the realized-return target. Direction hit rate is reported separately."
        ),
        "data_caveat": (
            "Results apply only to event/instrument rows with observed prices. Event notes, "
            "provided expected direction, and synthetic impact scores were excluded from the model."
        ),
    }
    metrics_path = ARTIFACTS_DIR / "event_test_metrics.json"
    metrics_path.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    logger.info(
        "Held-out test: MAE=%.4f%% RMSE=%.4f%% R2=%.4f direction hit rate=%.1f%%; "
        "training-median baseline MAE=%.4f%%.",
        metrics["mae"] * 100, metrics["rmse"] * 100, metrics["r2"],
        metrics["direction_hit_rate"] * 100, baseline_metrics["mae"] * 100,
    )
    logger.info("Saved event model and held-out predictions under %s.", ARTIFACTS_DIR)
    print(json.dumps(report, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
