from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from event_core import (
    ARTIFACTS_DIR, MODEL_V3_PATH, TARGET_HORIZON, direction_metrics, evaluate_model, load_config,
    load_event_dataset, outer_split, predict_outputs, require_gpu, run_device_summary,
    save_bundle, setup_logging, train_model, INDEX_ASSET, FEATURE_COLUMNS,
    event_class_metrics, event_date_sample_weights, return_classes,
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


def _compact_features(data, indices):
    panel = data.features[indices]
    price = panel[:, :, :len(FEATURE_COLUMNS)]
    return np.nan_to_num(np.concatenate((
        price[:, -1, :], price[:, -5:, :].mean(axis=1),
        price[:, -20:, :].mean(axis=1), price[:, -20:, :].std(axis=1),
        panel[:, -1, len(FEATURE_COLUMNS):],
        np.eye(len(data.categories), dtype=np.float32)[data.category_ids[indices]],
        np.eye(len(data.assets), dtype=np.float32)[data.asset_ids[indices]],
    ), axis=1), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def majority_class_predictions(data, train_idx, eval_idx, neutral_band, group_cols=()):
    train_stock = train_idx[data.instruments[train_idx] != INDEX_ASSET]
    eval_stock = eval_idx[data.instruments[eval_idx] != INDEX_ASSET]
    train_labels = return_classes(data.excess_targets[train_stock], neutral_band)
    train_frame = data.sample_frame.iloc[train_stock]
    eval_frame = data.sample_frame.iloc[eval_stock]
    weights = event_date_sample_weights(data.event_dates[train_stock])
    priors = np.bincount(train_labels, weights=weights, minlength=3)
    fallback = int(priors.argmax())
    if not group_cols:
        return np.full(len(eval_stock), fallback, dtype=int), fallback
    votes = {}
    for row_number, (_, row) in enumerate(train_frame.iterrows()):
        key = tuple(str(row[column]) for column in group_cols)
        votes.setdefault(key, np.zeros(3, dtype=np.float64))[train_labels[row_number]] += weights[row_number]
    predicted = []
    for _, row in eval_frame.iterrows():
        key = tuple(str(row[column]) for column in group_cols)
        predicted.append(int(votes[key].argmax()) if key in votes else fallback)
    return np.asarray(predicted, dtype=int), fallback


def simple_classifier_predictions(data, train_idx, eval_idx, neutral_band):
    train_stock = train_idx[data.instruments[train_idx] != INDEX_ASSET]
    eval_stock = eval_idx[data.instruments[eval_idx] != INDEX_ASSET]
    y_train = return_classes(data.excess_targets[train_stock], neutral_band)
    x_train, x_eval = _compact_features(data, train_stock), _compact_features(data, eval_stock)
    sample_weight = event_date_sample_weights(data.event_dates[train_stock])
    counts = np.bincount(y_train, minlength=3).astype(float)
    present = counts > 0
    class_weight = np.ones(3, dtype=np.float64)
    class_weight[present] = len(y_train) / (present.sum() * counts[present])
    weighted = sample_weight * class_weight[y_train]
    results = {}
    if len(np.unique(y_train)) < 2:
        label = int(np.bincount(y_train, weights=sample_weight, minlength=3).argmax())
        return {"Logistic regression": np.full(len(eval_stock), label),
                "Histogram gradient boosting": np.full(len(eval_stock), label)}, eval_stock
    logit = LogisticRegression(max_iter=1000, C=0.5, random_state=42)
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_train)
    logit.fit(x_scaled, y_train, sample_weight=weighted)
    results["Logistic regression"] = logit.predict(scaler.transform(x_eval)).astype(int)
    tree = HistGradientBoostingClassifier(
        max_iter=100, max_leaf_nodes=15, learning_rate=0.05,
        l2_regularization=1.0, random_state=42,
    )
    tree.fit(x_train, y_train, sample_weight=weighted)
    results["Histogram gradient boosting"] = tree.predict(x_eval).astype(int)
    return results, eval_stock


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
    if best.get("objective") != "market-relative DOWN/NEUTRAL/UP balanced accuracy":
        raise RuntimeError(
            "The saved settings predate the market-relative three-class model. Run "
            "01_preprocess_tune.py --trials 30 to build the v3 dataset and retune first."
        )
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
        "Final fit on %d event-instrument rows through %s; chronological test begins %s; "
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
        result["model"], dataset, test_idx, result["feature_mean"], result["feature_std"], device,
        neutral_band=result["neutral_band"],
    )
    market_pred_all, excess_pred_all, class_logits_all = predict_outputs(
        result["model"], dataset.features[test_idx], dataset.category_ids[test_idx],
        dataset.asset_ids[test_idx], result["feature_mean"], result["feature_std"], device,
    )
    baseline, baseline_fallbacks = naive_predictions(dataset, train_idx, test_idx)
    stock_mask = dataset.instruments[test_idx] != INDEX_ASSET
    stock_test_idx = test_idx[stock_mask]
    actual = dataset.targets[stock_test_idx]
    predicted_raw = predictions[stock_mask]
    baseline_raw = baseline[stock_mask]
    baseline_metrics = {
        "mae": float(np.mean(np.abs(actual - baseline_raw))),
        "rmse": float(np.sqrt(np.mean((actual - baseline_raw) ** 2))),
        "fallback_rows": int(baseline_fallbacks),
    }
    test_excess = dataset.excess_targets[stock_test_idx]
    actual_classes = return_classes(test_excess, result["neutral_band"])
    class_names = np.asarray(["DOWN", "NEUTRAL", "UP"])
    stock_logits = class_logits_all[stock_mask]
    predicted_classes = stock_logits.argmax(axis=1)
    class_probabilities = torch.softmax(torch.as_tensor(stock_logits), dim=1).numpy()
    classifier_baselines = {}
    for name, predictions_class in [
        ("Training class majority", majority_class_predictions(
            dataset, train_idx, test_idx, result["neutral_band"]
        )[0]),
        ("Category-group majority", majority_class_predictions(
            dataset, train_idx, test_idx, result["neutral_band"], ("category_group",)
        )[0]),
        ("Category and stock majority", majority_class_predictions(
            dataset, train_idx, test_idx, result["neutral_band"], ("category_group", "instrument")
        )[0]),
    ]:
        class_metrics = event_class_metrics(
            np.eye(3, dtype=np.float32)[predictions_class], test_excess,
            dataset.event_dates[stock_test_idx], result["neutral_band"],
        )
        classifier_baselines[name] = class_metrics
    simple_predictions, simple_eval_idx = simple_classifier_predictions(
        dataset, train_idx, test_idx, result["neutral_band"],
    )
    if not np.array_equal(simple_eval_idx, stock_test_idx):
        raise RuntimeError("Internal baseline/test row alignment failed.")
    for name, predictions_class in simple_predictions.items():
        classifier_baselines[name] = event_class_metrics(
            np.eye(3, dtype=np.float32)[predictions_class], test_excess,
            dataset.event_dates[stock_test_idx], result["neutral_band"],
        )
    test_frame = dataset.sample_frame.iloc[stock_test_idx].copy().reset_index(drop=True)
    test_frame["Actual_Return_5_Session_Pct"] = 100.0 * actual
    test_frame["Predicted_Return_5_Session_Pct"] = 100.0 * predicted_raw
    test_frame["Naive_Training_Median_Return_Pct"] = 100.0 * baseline_raw
    test_frame["Actual_Nifty_Return_5_Session_Pct"] = 100.0 * dataset.market_targets[stock_test_idx]
    test_frame["Predicted_Nifty_Return_5_Session_Pct"] = 100.0 * market_pred_all[stock_mask]
    test_frame["Actual_Excess_Return_vs_Nifty_Pct"] = 100.0 * test_excess
    test_frame["Predicted_Excess_Return_vs_Nifty_Pct"] = 100.0 * excess_pred_all[stock_mask]
    test_frame["Actual_Direction"] = class_names[actual_classes]
    test_frame["Predicted_Direction"] = class_names[predicted_classes]
    test_frame["Down_Score_Uncalibrated"] = class_probabilities[:, 0]
    test_frame["Neutral_Score_Uncalibrated"] = class_probabilities[:, 1]
    test_frame["Up_Score_Uncalibrated"] = class_probabilities[:, 2]
    test_frame["Direction_Correct"] = predicted_classes == actual_classes
    test_frame["Training_Majority_Direction"] = class_names[majority_class_predictions(
        dataset, train_idx, test_idx, result["neutral_band"]
    )[0]]
    test_frame.to_csv(ARTIFACTS_DIR / "test_event_stock_predictions_v3.csv", index=False)
    pd.DataFrame(result["history"]).to_csv(ARTIFACTS_DIR / "training_history_v3.csv", index=False)

    support = dataset.sample_frame.iloc[train_idx].query("instrument != @INDEX_ASSET").groupby(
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
        "neutral_band": float(result["neutral_band"]),
        "direction_head": "DOWN / NEUTRAL / UP on five-session stock excess return vs Nifty 50; scores uncalibrated",
        "direction_tuning_objective": best.get("objective"),
        "best_tuning_study": best.get("study_name"),
        "gpu": run_device_summary(device),
        "label": "Nifty benchmark prediction plus stock excess-return prediction",
        "test_period_previously_seen_in_v2": bool(config.get("evaluated_test_period_previously_seen", True)),
    }
    model_path = MODEL_V3_PATH
    save_bundle(
        model_path, result["model"], dataset, params,
        result["feature_mean"], result["feature_std"], metadata,
    )
    report = {
        "test_metrics": metrics,
        "naive_training_median_baseline": baseline_metrics,
        "three_class_baselines": classifier_baselines,
        "transformer_minus_majority_balanced_accuracy": (
            metrics["balanced_direction_accuracy"] - classifier_baselines["Training class majority"]["balanced_direction_accuracy"]
        ),
        "model_minus_median_baseline_mae_fraction": metrics["mae"] - baseline_metrics["mae"],
        "best_parameters": params,
        "epochs_used": epochs,
        "test_split_date": test_start.date().isoformat(),
        "unique_usable_event_dates": len(unique_dates),
        "gpu": metadata["gpu"],
        "interpretation": (
            "The model predicts a Nifty 50 benchmark return and stock excess return. "
            "DOWN/NEUTRAL/UP describes relative stock performance versus Nifty; softmax scores are not calibrated probabilities."
        ),
        "data_caveat": (
            "Event date price reactions are historical proxies, not actual news outcomes or causal estimates. "
            "Expected direction and synthetic impact fields are excluded because their forecast-time provenance is unknown."
        ),
        "evaluation_caveat": (
            "This chronological period was previously evaluated during v2 development; these v3 results are exploratory, "
            "not a fresh untouched estimate. A new later period is needed for a genuinely prospective test."
        ),
    }
    metrics_path = ARTIFACTS_DIR / "event_test_metrics_v3.json"
    metrics_path.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    logger.info(
        "Chronological test: stock MAE=%.4f%% RMSE=%.4f%% R2=%.4f "
        "3-class balanced_accuracy=%.1f%% macro_F1=%.1f%% majority_baseline=%.1f%%.",
        metrics["mae"] * 100, metrics["rmse"] * 100, metrics["r2"],
        metrics["balanced_direction_accuracy"] * 100,
        metrics["macro_f1"] * 100,
        classifier_baselines["Training class majority"]["balanced_direction_accuracy"] * 100,
    )
    logger.info("Saved event model and held-out predictions under %s.", ARTIFACTS_DIR)
    print(json.dumps(report, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
