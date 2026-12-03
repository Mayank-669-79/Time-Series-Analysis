from __future__ import annotations

import argparse
import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import torch
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from event_core import (
    ARTIFACTS_DIR, CATEGORY_GROUPS, EVENT_DIR, EVENT_INPUT, INDEX_ASSET, INDEX_SYMBOL,
    SAMPLE_CSV_PATH, SAMPLE_PATH, TARGET_HORIZON, EventDataset, build_event_dataset,
    ensure_directories, inner_split, load_config, load_constituents,
    load_events, load_prices, outer_split, require_gpu, run_device_summary,
    save_event_dataset, setup_logging, train_model, evaluate_model,
    event_class_metrics, event_date_sample_weights, neutral_band_from_training,
    return_classes, rolling_validation_splits, FEATURE_COLUMNS,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare realized Nifty 50 event returns and tune a small Transformer on CUDA."
    )
    parser.add_argument("--events", type=Path, default=EVENT_INPUT, help="Input past-events CSV.")
    parser.add_argument("--trials", type=int, help="Total completed TPE trials to retain in this study.")
    parser.add_argument("--refresh", action="store_true", help="Refresh market prices from the provider.")
    parser.add_argument("--use-cache", action="store_true", help="Use local price caches only; do not contact Yahoo Finance.")
    parser.add_argument("--smoke", action="store_true", help="Run a one-epoch synthetic CUDA smoke check.")
    return parser.parse_args()


def seed_all(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def choose_params(trial: optuna.Trial, config: dict) -> dict:
    space = config["search_space"]
    return {
        "embed_dim": trial.suggest_categorical("embed_dim", space["embed_dim"]),
        "num_heads": trial.suggest_categorical("num_heads", space["num_heads"]),
        "ff_dim": trial.suggest_categorical("ff_dim", space["ff_dim"]),
        "num_layers": trial.suggest_int("num_layers", int(space["num_layers"][0]), int(space["num_layers"][1])),
        "dropout": trial.suggest_float("dropout", float(space["dropout"][0]), float(space["dropout"][1])),
        "learning_rate": trial.suggest_float(
            "learning_rate", float(space["learning_rate"][0]), float(space["learning_rate"][1]), log=True
        ),
        "batch_size": trial.suggest_categorical("batch_size", space["batch_size"]),
        "weight_decay": trial.suggest_float(
            "weight_decay", float(space["weight_decay"][0]), float(space["weight_decay"][1]), log=True
        ),
        "classification_loss_weight": trial.suggest_categorical(
            "classification_loss_weight", space["classification_loss_weight"]
        ),
    }


def _study_signature(events_path: Path, config: dict) -> str:
    digest = hashlib.sha256()
    digest.update(events_path.read_bytes())
    digest.update(str(config.get("project_version", "event_returns_v1")).encode())
    digest.update(json.dumps(config["search_space"], sort_keys=True).encode())
    digest.update(str(config.get("tuning_objective", "event_date_direction_v2")).encode())
    return digest.hexdigest()[:10]


def tune(
    data: EventDataset, train_idx: np.ndarray, val_idx: np.ndarray, config: dict,
    logger: logging.Logger, trials: int, study_name: str, device: torch.device,
    split_info: dict,
) -> optuna.Study:
    storage_path = EVENT_DIR / "event_optuna.sqlite3"
    storage = f"sqlite:///{storage_path.resolve().as_posix()}"
    sampler = optuna.samplers.TPESampler(
        seed=int(config["seed"]),
        n_startup_trials=min(int(config.get("tpe_startup_trials", 10)), max(1, trials)),
    )
    study = optuna.create_study(
        study_name=study_name, storage=storage, load_if_exists=True, direction="maximize",
        sampler=sampler, pruner=optuna.pruners.NopPruner(),
    )
    target = max(1, int(trials))
    complete = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
    retry_allowance = max(5, target // 3)
    attempts = 0
    attempt_limit = max(0, target - complete) + retry_allowance
    logger.info(
        "Optuna TPE study %s: completed=%d/%d, one inner chronological validation block, "
        "test period excluded; device=%s.",
        study_name, complete, target, torch.cuda.get_device_name(device),
    )

    def objective(trial: optuna.Trial) -> float:
        params = choose_params(trial, config)
        seed_all(int(config["seed"]) + trial.number)
        result = train_model(
            data, train_idx, val_idx, params, config, device, logger,
            max_epochs=int(config["tuning_epochs"]),
            patience=int(config["tuning_patience"]),
            log_epochs=bool(config.get("log_tuning_epochs", False)),
        )
        metrics, predictions = evaluate_model(
            result["model"], data, val_idx,
            result["feature_mean"], result["feature_std"], device,
            neutral_band=result["neutral_band"],
        )
        stock_mask = data.instruments[val_idx] != INDEX_ASSET
        residuals = data.targets[val_idx][stock_mask] - predictions[stock_mask]
        trial.set_user_attr("best_epoch", int(result["best_epoch"]))
        trial.set_user_attr("validation_mae", metrics["mae"])
        trial.set_user_attr("validation_rmse", metrics["rmse"])
        trial.set_user_attr("validation_r2", metrics["r2"])
        trial.set_user_attr("validation_direction_hit_rate", metrics["direction_hit_rate"])
        trial.set_user_attr(
            "validation_date_weighted_direction_hit_rate",
            metrics["date_weighted_direction_hit_rate"],
        )
        trial.set_user_attr("validation_balanced_direction_accuracy", metrics["balanced_direction_accuracy"])
        trial.set_user_attr("validation_macro_f1", metrics["macro_f1"])
        trial.set_user_attr("residual_q05", float(np.quantile(residuals, 0.05)))
        trial.set_user_attr("residual_q95", float(np.quantile(residuals, 0.95)))
        logger.info(
            "trial=%d best_epoch=%d balanced_accuracy=%.1f%% macro_F1=%.1f%% "
            "val_raw_MAE=%.4f%% neutral_band=%.2f%% params=%s",
            trial.number, result["best_epoch"],
            metrics["balanced_direction_accuracy"] * 100,
            metrics["macro_f1"] * 100, metrics["mae"] * 100,
            result["neutral_band"] * 100, params,
        )
        del result, predictions
        torch.cuda.empty_cache()
        return float(metrics["balanced_direction_accuracy"])

    def checkpoint(current_study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        export_path = EVENT_DIR / "optuna_event_trials.csv"
        current_study.trials_dataframe(
            attrs=("number", "value", "state", "params", "user_attrs")
        ).to_csv(export_path, index=False)
        complete_trials = [
            item for item in current_study.trials
            if item.state == optuna.trial.TrialState.COMPLETE
        ]
        if complete_trials:
            best = current_study.best_trial
            payload = {
                "best_params": best.params,
                "best_value": best.value,
                "objective": "market-relative DOWN/NEUTRAL/UP balanced accuracy",
                "best_epochs": int(best.user_attrs.get("best_epoch", 1)),
                "validation_metrics": {
                    "mae": best.user_attrs.get("validation_mae"),
                    "rmse": best.user_attrs.get("validation_rmse"),
                    "r2": best.user_attrs.get("validation_r2"),
                    "direction_hit_rate": best.user_attrs.get("validation_direction_hit_rate"),
                    "date_weighted_direction_hit_rate": best.user_attrs.get(
                        "validation_date_weighted_direction_hit_rate"
                    ),
                    "balanced_direction_accuracy": best.user_attrs.get(
                        "validation_balanced_direction_accuracy"
                    ),
                    "macro_f1": best.user_attrs.get("validation_macro_f1"),
                },
                "validation_residual_quantiles": {
                    "q05": best.user_attrs.get("residual_q05"),
                    "q95": best.user_attrs.get("residual_q95"),
                },
                "completed_trials": len(complete_trials),
                "target_total_trials": target,
                "study_name": current_study.study_name,
                "updated_at": datetime.now().isoformat(timespec="seconds"),
                **split_info,
            }
            path = ARTIFACTS_DIR / "best_hyperparameters.json"
            temporary = path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            temporary.replace(path)
        logger.info("Trial %d state=%s value=%s", trial.number, trial.state.name, trial.value)

    while complete < target and attempts < attempt_limit:
        batch = min(target - complete, attempt_limit - attempts)
        study.optimize(
            objective, n_trials=batch, n_jobs=1, callbacks=[checkpoint],
            gc_after_trial=True, show_progress_bar=False,
            catch=(FloatingPointError,),
        )
        attempts += batch
        complete = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
        logger.info("TPE progress: %d/%d completed trials.", complete, target)
    if complete < target:
        failed = sum(t.state == optuna.trial.TrialState.FAIL for t in study.trials)
        raise RuntimeError(
            f"Tuning stopped at {complete}/{target} completed trials ({failed} failed). "
            f"The Optuna database is preserved at {storage_path}; check the log for the failing trial."
        )
    return study


def _baseline_matrix(data: EventDataset, indices: np.ndarray) -> np.ndarray:
    panel = data.features[indices]
    price = panel[:, :, :len(FEATURE_COLUMNS)]
    numeric = np.concatenate((
        price[:, -1, :],
        price[:, -5:, :].mean(axis=1),
        price[:, -20:, :].mean(axis=1),
        price[:, -20:, :].std(axis=1),
        panel[:, -1, len(FEATURE_COLUMNS):],
        np.eye(len(data.categories), dtype=np.float32)[data.category_ids[indices]],
        np.eye(len(data.assets), dtype=np.float32)[data.asset_ids[indices]],
    ), axis=1)
    return np.nan_to_num(numeric, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _simple_baseline_predictions(
    data: EventDataset, train_idx: np.ndarray, val_idx: np.ndarray, neutral_band: float,
) -> dict[str, tuple[np.ndarray, dict[str, float]]]:
    train_stock = train_idx[data.instruments[train_idx] != INDEX_ASSET]
    val_stock = val_idx[data.instruments[val_idx] != INDEX_ASSET]
    y_train = return_classes(data.excess_targets[train_stock], neutral_band)
    y_val = data.excess_targets[val_stock]
    x_train, x_val = _baseline_matrix(data, train_stock), _baseline_matrix(data, val_stock)
    date_weights = event_date_sample_weights(data.event_dates[train_stock])
    counts = np.bincount(y_train, minlength=3).astype(float)
    present = counts > 0
    class_weight = np.ones(3, dtype=np.float64)
    class_weight[present] = len(y_train) / (present.sum() * counts[present])
    weighted = date_weights * class_weight[y_train]
    models = {
        "Majority baseline": DummyClassifier(strategy="prior"),
        "Logistic regression": LogisticRegression(max_iter=1000, C=0.5, random_state=42),
        "Histogram gradient boosting": HistGradientBoostingClassifier(
            max_iter=100, max_leaf_nodes=15, learning_rate=0.05,
            l2_regularization=1.0, random_state=42,
        ),
    }
    output = {}
    for name, estimator in models.items():
        if len(np.unique(y_train)) < 2:
            predicted = np.full(len(val_stock), int(np.bincount(y_train, weights=date_weights, minlength=3).argmax()))
        else:
            weights = date_weights if name == "Majority baseline" else weighted
            estimator.fit(x_train, y_train, sample_weight=weights)
            predicted = estimator.predict(x_val).astype(int)
        metrics = event_class_metrics(
            np.eye(3, dtype=np.float32)[predicted], y_val,
            data.event_dates[val_stock], neutral_band,
        )
        output[name] = (predicted, metrics)
    return output


def select_by_walk_forward(
    study: optuna.Study, data: EventDataset, development_idx: np.ndarray,
    inner_train_idx: np.ndarray, validation_idx: np.ndarray, config: dict,
    logger: logging.Logger, device: torch.device,
) -> dict:
    """Re-rank the top TPE candidates on multiple expanding validation windows."""
    folds = rolling_validation_splits(
        data, development_idx, n_splits=int(config.get("walk_forward_folds", 3)),
    )
    candidates = sorted(
        [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE],
        key=lambda trial: float(trial.value), reverse=True,
    )[:max(1, int(config.get("walk_forward_top_trials", 3)))]
    rows: list[dict] = []
    candidate_scores: dict[int, list[dict]] = {trial.number: [] for trial in candidates}
    for fold_number, (fit_idx, val_idx, start, end) in enumerate(folds, start=1):
        neutral_band = neutral_band_from_training(data, fit_idx, config)
        baselines = _simple_baseline_predictions(data, fit_idx, val_idx, neutral_band)
        for name, (_, metrics) in baselines.items():
            rows.append({
                "fold": fold_number, "validation_start": start, "validation_end": end,
                "model": name, "balanced_accuracy": metrics["balanced_direction_accuracy"],
                "macro_f1": metrics["macro_f1"], "date_weighted_accuracy": metrics["date_weighted_direction_hit_rate"],
                "neutral_band": neutral_band, "mae": np.nan,
            })
        for trial in candidates:
            seed_all(int(config["seed"]) + int(trial.number) * 17 + fold_number)
            max_epochs = max(2, int(trial.user_attrs.get("best_epoch", 8)))
            result = train_model(
                data, fit_idx, val_idx, trial.params, config, device, logger,
                max_epochs=max_epochs, patience=max(2, int(config.get("tuning_patience", 5))),
                log_epochs=False,
            )
            metrics, _ = evaluate_model(
                result["model"], data, val_idx, result["feature_mean"], result["feature_std"],
                device, neutral_band=result["neutral_band"],
            )
            score = {
                "fold": fold_number, "validation_start": start, "validation_end": end,
                "model": f"Transformer trial {trial.number}",
                "balanced_accuracy": metrics["balanced_direction_accuracy"],
                "macro_f1": metrics["macro_f1"],
                "date_weighted_accuracy": metrics["date_weighted_direction_hit_rate"],
                "neutral_band": result["neutral_band"], "mae": metrics["mae"],
            }
            rows.append(score)
            candidate_scores[trial.number].append(score)
            del result
            torch.cuda.empty_cache()
        logger.info("Completed expanding validation block %d/%d (%s to %s).", fold_number, len(folds), start, end)

    summaries = {}
    for trial in candidates:
        values = candidate_scores[trial.number]
        summaries[trial.number] = {
            "mean_balanced_accuracy": float(np.mean([row["balanced_accuracy"] for row in values])),
            "std_balanced_accuracy": float(np.std([row["balanced_accuracy"] for row in values])),
            "mean_macro_f1": float(np.mean([row["macro_f1"] for row in values])),
            "mean_stock_return_mae": float(np.mean([row["mae"] for row in values])),
            "folds": len(values),
            "params": trial.params,
        }
    selected = max(
        candidates,
        key=lambda trial: (
            summaries[trial.number]["mean_balanced_accuracy"],
            summaries[trial.number]["mean_macro_f1"],
            -summaries[trial.number]["mean_stock_return_mae"],
        ),
    )
    summary_frame = pd.DataFrame(rows)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_frame.to_csv(ARTIFACTS_DIR / "walk_forward_model_comparison.csv", index=False)
    report = {
        "method": "Expanding chronological windows grouped by event date; five-session boundary purge; no final test rows.",
        "tpe_trials_each_used_one_validation_block": True,
        "candidate_trials": [trial.number for trial in candidates],
        "selected_trial": int(selected.number),
        "selection_rule": "highest mean market-relative 3-class balanced accuracy; macro-F1 and raw-return MAE break ties",
        "candidate_summary": summaries,
        "folds": [
            {"fold": index, "validation_start": start, "validation_end": end,
             "training_event_dates": int(len(set(data.event_dates[fit_idx]))),
             "validation_event_dates": int(len(set(data.event_dates[val_idx])))}
            for index, (fit_idx, val_idx, start, end) in enumerate(folds, start=1)
        ],
        "baseline_summary": summary_frame[summary_frame["model"].isin([
            "Majority baseline", "Logistic regression", "Histogram gradient boosting",
        ])].groupby("model")[["balanced_accuracy", "macro_f1", "date_weighted_accuracy"]].mean().to_dict("index"),
    }
    (ARTIFACTS_DIR / "walk_forward_model_comparison.json").write_text(
        json.dumps(report, indent=2, default=float), encoding="utf-8",
    )

    # Refit the selected TPE configuration on the original inner split to refresh
    # validation residuals and training-derived neutral-band metadata.
    seed_all(int(config["seed"]) + int(selected.number))
    best_epoch = max(2, int(selected.user_attrs.get("best_epoch", 8)))
    final_validation_fit = train_model(
        data, inner_train_idx, validation_idx, selected.params, config, device, logger,
        max_epochs=best_epoch, patience=max(2, int(config.get("tuning_patience", 5))),
        log_epochs=False,
    )
    val_metrics, val_predictions = evaluate_model(
        final_validation_fit["model"], data, validation_idx,
        final_validation_fit["feature_mean"], final_validation_fit["feature_std"], device,
        neutral_band=final_validation_fit["neutral_band"],
    )
    val_stock = data.instruments[validation_idx] != INDEX_ASSET
    residuals = data.targets[validation_idx][val_stock] - val_predictions[val_stock]
    best_path = ARTIFACTS_DIR / "best_hyperparameters.json"
    payload = json.loads(best_path.read_text(encoding="utf-8"))
    payload.update({
        "best_params": selected.params,
        "best_epochs": int(final_validation_fit["best_epoch"]),
        "best_value": summaries[selected.number]["mean_balanced_accuracy"],
        "objective": "market-relative DOWN/NEUTRAL/UP balanced accuracy",
        "selection_method": "Top TPE candidates reranked on three expanding chronological validation windows.",
        "selected_tpe_trial": int(selected.number),
        "walk_forward_validation": report,
        "neutral_band": final_validation_fit["neutral_band"],
        "validation_metrics": {
            key: val_metrics[key] for key in (
                "mae", "rmse", "r2", "direction_hit_rate", "date_weighted_direction_hit_rate",
                "balanced_direction_accuracy", "macro_f1", "excess_return_mae", "market_return_mae",
            )
        },
        "validation_residual_quantiles": {
            "q05": float(np.quantile(residuals, 0.05)),
            "q95": float(np.quantile(residuals, 0.95)),
        },
    })
    best_path.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")
    logger.info(
        "Walk-forward selected TPE trial %d: mean balanced accuracy %.1f%% across %d blocks. "
        "Baseline comparison saved beside it.",
        selected.number, summaries[selected.number]["mean_balanced_accuracy"] * 100, len(folds),
    )
    return report


def _write_data_report(
    data: EventDataset, events: pd.DataFrame, train_idx: np.ndarray, test_idx: np.ndarray,
    test_start: pd.Timestamp, unique_dates: list[str], config: dict, device: torch.device,
) -> dict:
    train_dates = sorted(set(data.event_dates[train_idx].tolist()))
    test_dates = sorted(set(data.event_dates[test_idx].tolist()))
    report = {
        "input_event_rows": int(len(events)),
        "unique_input_event_dates": int(events["event_date"].nunique()),
        "usable_event_stock_samples": int(len(data.targets)),
        "usable_event_dates": int(len(unique_dates)),
        "usable_event_date_range": [min(unique_dates), max(unique_dates)],
        "outer_train_ratio_by_unique_usable_event_dates": float(config["train_ratio"]),
        "outer_test_ratio_by_unique_usable_event_dates": round(1 - float(config["train_ratio"]), 4),
        "split_date": test_start.date().isoformat(),
        "train_event_dates": [min(train_dates), max(train_dates)],
        "test_event_dates": [min(test_dates), max(test_dates)],
        "train_samples_after_purge": int(len(train_idx)),
        "test_samples": int(len(test_idx)),
        "target": {
            "market_component": "same-date Nifty 50 five-session return, learned from explicit index rows",
            "stock_component": "stock five-session return minus the same-date Nifty 50 return",
            "direction_classes": "DOWN / NEUTRAL / UP on stock excess return; neutral band derived from training dates only",
        },
        "additional_observed_horizons_sessions": [1, 5, 20],
        "features": [
            "30 prior Nifty 50 / stock price sessions",
            "coarse event category and event-title keyword flags available at forecast time",
            "instrument identity",
        ],
        "excluded_as_model_inputs": [
            "provided expected_nifty_direction (forecast-time provenance not verified)",
            "synthetic_impact_score_1_to_5 (synthetic impact rating)",
            "event_notes and source_url",
        ],
        "gpu": run_device_summary(device),
        "caveat": (
            "These are price-derived event-window proxies, not actual news outcomes or proof of causation. "
            "Stock response is decomposed into same-date Nifty movement plus stock excess return. "
            "The provided direction/impact fields are excluded because their forecast-time provenance "
            "cannot be verified. Missing price history is excluded and listed in skipped_event_rows.csv."
        ),
        "input_data_status_counts": events["data_status"].value_counts().to_dict(),
        "category_counts": events["category"].value_counts().to_dict(),
    }
    path = ARTIFACTS_DIR / "event_data_report.json"
    path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def smoke_check(config: dict, logger: logging.Logger, device: torch.device) -> None:
    count = 96
    rng = np.random.default_rng(int(config["seed"]))
    dates = pd.bdate_range("2020-01-01", periods=count).strftime("%Y-%m-%d").to_numpy()
    features = rng.normal(size=(count, int(config["lookback"]), len(FEATURE_COLUMNS) + 14)).astype(np.float32)
    cats = rng.integers(0, len(CATEGORY_GROUPS), size=count)
    asset_count = 51
    asset_ids = rng.integers(0, asset_count, size=count)
    targets = (
        0.002 * cats + 0.001 * asset_ids / asset_count +
        0.01 * features[:, -1, 0] + rng.normal(0, 0.02, size=count)
    ).astype(np.float32)
    market_targets = (0.003 * np.sin(np.arange(count) / 5)).astype(np.float32)
    excess_targets = targets.copy()
    data = EventDataset(
        features=features, category_ids=cats, asset_ids=asset_ids, targets=targets,
        market_targets=market_targets, excess_targets=excess_targets,
        event_dates=dates,
        target_end_dates=(pd.to_datetime(dates) + pd.Timedelta(days=7)).strftime("%Y-%m-%d").to_numpy(),
        event_ids=np.arange(count).astype(str), event_names=np.full(count, "Synthetic event"),
        category_names=np.full(count, "Other"), category_groups=np.full(count, "other"),
        instruments=np.asarray([f"ASSET{i}" for i in asset_ids]), assets=[INDEX_ASSET] + [f"TEST{i}" for i in range(50)],
        categories=list(CATEGORY_GROUPS), observations=pd.DataFrame(), sample_frame=pd.DataFrame(),
    )
    params = {
        "embed_dim": 16, "num_heads": 2, "ff_dim": 32, "num_layers": 1,
        "dropout": 0.1, "learning_rate": 0.001, "batch_size": 16, "weight_decay": 1e-4,
        "classification_loss_weight": 0.5,
    }
    result = train_model(
        data, np.arange(64), np.arange(64, count), params, config, device, logger,
        max_epochs=1, patience=1, log_epochs=True,
    )
    metrics, _ = evaluate_model(
        result["model"], data, np.arange(64, count),
        result["feature_mean"], result["feature_std"], device,
    )
    if not np.isfinite(metrics["mae"]):
        raise RuntimeError("Synthetic GPU smoke produced a non-finite validation metric.")
    logger.info(
        "Synthetic CUDA smoke passed on %s: validation MAE=%.4f%%.",
        torch.cuda.get_device_name(device), metrics["mae"] * 100,
    )


def main() -> int:
    args = parse_args()
    config = load_config()
    ensure_directories()
    logger = setup_logging("nifty50_event_preprocess_tune")
    device = require_gpu(config)
    logger.info("Event tuning device: %s; VRAM %.2f GiB.",
                torch.cuda.get_device_name(device),
                torch.cuda.get_device_properties(device).total_memory / 1024**3)
    if args.smoke:
        smoke_check(config, logger, device)
        return 0
    if args.trials is not None and args.trials < 1:
        raise ValueError("--trials must be a positive integer.")
    if args.refresh and args.use_cache:
        raise ValueError("Choose either --refresh or --use-cache, not both.")

    events_path = args.events.resolve()
    events = load_events(events_path)
    constituents = load_constituents()
    symbols = [INDEX_SYMBOL] + constituents["Ticker"].tolist()
    prices, download_report = load_prices(
        symbols, config, logger, refresh=args.refresh, cache_only=args.use_cache,
    )
    if INDEX_SYMBOL not in prices:
        raise RuntimeError(
            "Could not get Nifty 50 index prices. Check Internet/Yahoo Finance, or save the "
            "official Nifty historical export as data/events/official_nifty50_history.csv."
        )
    if download_report["Status"].eq("failed").any():
        failed = download_report.loc[download_report["Status"].eq("failed"), "Ticker"].tolist()
        logger.warning("Price rows unavailable for %d instruments: %s", len(failed), ", ".join(failed[:20]))

    data = build_event_dataset(events, prices, constituents, config, logger)
    save_event_dataset(data)
    train_idx, test_idx, test_start, unique_dates = outer_split(data, float(config["train_ratio"]))
    inner_train_idx, validation_idx, validation_start = inner_split(
        data, train_idx, float(config["inner_validation_ratio"])
    )
    split_info = {
        "outer_train_ratio": float(config["train_ratio"]),
        "test_start_date": test_start.date().isoformat(),
        "inner_validation_start_date": validation_start.date().isoformat(),
        "unique_event_date_split": True,
        "forward_label_purge_sessions": TARGET_HORIZON,
    }
    report = _write_data_report(
        data, events, train_idx, test_idx, test_start, unique_dates, config, device
    )
    report["inner_tuning_train_samples"] = int(len(inner_train_idx))
    report["inner_validation_samples"] = int(len(validation_idx))
    report["inner_validation_start_date"] = validation_start.date().isoformat()
    (ARTIFACTS_DIR / "event_data_report.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    logger.info(
        "Dataset saved: %s samples, train=%d/test=%d (70:30 by event date before a 5-session boundary purge), "
        "inner tuning train=%d/validation=%d.",
        len(data.targets), len(train_idx), len(test_idx), len(inner_train_idx), len(validation_idx),
    )

    trials = int(args.trials or config["n_trials"])
    signature = _study_signature(events_path, config)
    study_name = f"nifty50_event_direction_tpe_{signature}"
    study = tune(
        data, inner_train_idx, validation_idx, config, logger, trials, study_name, device, split_info
    )
    validation_report = select_by_walk_forward(
        study, data, train_idx, inner_train_idx, validation_idx, config, logger, device,
    )
    (ARTIFACTS_DIR / "event_data_report.json").write_text(
        json.dumps({**report, "walk_forward_validation_blocks": validation_report["folds"],
                    "test_period_previously_seen": bool(config.get("evaluated_test_period_previously_seen", True))},
                   indent=2, default=str), encoding="utf-8",
    )
    selected_payload = json.loads((ARTIFACTS_DIR / "best_hyperparameters.json").read_text(encoding="utf-8"))
    logger.info(
        "Market-relative configuration saved to %s (walk-forward balanced accuracy %.2f%%). "
        "The chronological test rows were excluded from fitting; prior v2 results used the same period, "
        "so treat v3 test scores as exploratory rather than a fresh blind estimate.",
        ARTIFACTS_DIR / "best_hyperparameters.json",
        selected_payload.get("best_value", study.best_value) * 100,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
