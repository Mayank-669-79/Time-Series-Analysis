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

from event_core import (
    ARTIFACTS_DIR, CATEGORY_GROUPS, EVENT_DIR, EVENT_INPUT, INDEX_ASSET, INDEX_SYMBOL,
    SAMPLE_CSV_PATH, SAMPLE_PATH, TARGET_HORIZON, EventDataset, build_event_dataset,
    ensure_directories, inner_split, load_config, load_constituents,
    load_events, load_prices, outer_split, require_gpu, run_device_summary,
    save_event_dataset, setup_logging, train_model, evaluate_model,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare realized Nifty 50 event returns and tune a small Transformer on CUDA."
    )
    parser.add_argument("--events", type=Path, default=EVENT_INPUT, help="Input past-events CSV.")
    parser.add_argument("--trials", type=int, help="Total completed TPE trials to retain in this study.")
    parser.add_argument("--refresh", action="store_true", help="Refresh market prices from the provider.")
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
        "direction_loss_weight": trial.suggest_categorical(
            "direction_loss_weight", space["direction_loss_weight"]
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
        )
        residuals = data.targets[val_idx] - predictions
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
        trial.set_user_attr("residual_q05", float(np.quantile(residuals, 0.05)))
        trial.set_user_attr("residual_q95", float(np.quantile(residuals, 0.95)))
        logger.info(
            "trial=%d best_epoch=%d date_weighted_hit=%.1f%% row_hit=%.1f%% "
            "val_MAE=%.4f%% params=%s",
            trial.number, result["best_epoch"],
            metrics["date_weighted_direction_hit_rate"] * 100,
            metrics["direction_hit_rate"] * 100, metrics["mae"] * 100, params,
        )
        del result, predictions
        torch.cuda.empty_cache()
        return float(metrics["date_weighted_direction_hit_rate"])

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
                "objective": "event-date-weighted direction hit rate",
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
        "target": "realized close-to-close return over the five trading sessions after the effective event session",
        "additional_observed_horizons_sessions": [1, 5, 20],
        "features": [
            "30 prior Nifty 50 / stock price sessions",
            "coarse event category",
            "instrument identity",
        ],
        "excluded_as_model_inputs": [
            "provided expected_nifty_direction (subjective expectation)",
            "synthetic_impact_score_1_to_5 (synthetic impact rating)",
            "event_notes and source_url",
        ],
        "gpu": run_device_summary(device),
        "caveat": (
            "The event CSV has no realized returns or event ticker column. Returns are derived "
            "from price closes. Pre-inception dates and rows without sufficient actual price "
            "coverage are excluded and listed in skipped_event_rows.csv."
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
    features = rng.normal(size=(count, int(config["lookback"]), 7)).astype(np.float32)
    cats = rng.integers(0, len(CATEGORY_GROUPS), size=count)
    asset_count = 51
    asset_ids = rng.integers(0, asset_count, size=count)
    targets = (
        0.002 * cats + 0.001 * asset_ids / asset_count +
        0.01 * features[:, -1, 0] + rng.normal(0, 0.02, size=count)
    ).astype(np.float32)
    data = EventDataset(
        features=features, category_ids=cats, asset_ids=asset_ids, targets=targets,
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

    events_path = args.events.resolve()
    events = load_events(events_path)
    constituents = load_constituents()
    symbols = [INDEX_SYMBOL] + constituents["Ticker"].tolist()
    prices, download_report = load_prices(symbols, config, logger, refresh=args.refresh)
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
    logger.info(
        "Direction-focused configuration saved to %s (event-date-weighted validation hit %.2f%%). "
        "The final 30%% chronological test rows were not used for tuning.",
        ARTIFACTS_DIR / "best_hyperparameters.json", study.best_value * 100,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
