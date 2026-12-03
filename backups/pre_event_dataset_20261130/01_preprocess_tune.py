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
from sklearn.preprocessing import StandardScaler

from project_core import (
    ARTIFACTS_DIR, CACHE_DIR, DATA_DIR, PANEL_PATH, build_feature_panel,
    NumericalInstabilityError, download_prices, ensure_directories, fit_model, load_config,
    load_constituents, make_sequence_data, make_synthetic_prices,
    scaler_for_cutoff, seed_everything, setup_logging,
)

STUDY_NAME_PREFIX = "nifty500_transformer_tpe_walk_forward_"
SEARCH_SPACE_VERSION = "search_v3"


def study_name_for_signature(signature: str, n_folds: int) -> str:
    """Keep search-space and fold-count variants in separate Optuna studies."""
    return f"{STUDY_NAME_PREFIX}{signature}_{SEARCH_SPACE_VERSION}_folds{int(n_folds)}"


def trial_export_name(n_folds: int) -> str:
    return f"optuna_trials_{SEARCH_SPACE_VERSION}_folds{int(n_folds)}.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download/prepare Nifty 500 data and tune a Transformer on CUDA."
    )
    parser.add_argument("--tickers", help="Comma-separated symbols for a smaller run, e.g. TCS,INFY.")
    parser.add_argument("--max-tickers", type=int, help="Use only the first N constituents (useful for a short pilot).")
    parser.add_argument("--start", help="Override the history start date (YYYY-MM-DD).")
    parser.add_argument("--end", help="Override the exclusive history end date (YYYY-MM-DD).")
    parser.add_argument("--trials", type=int, help="Total completed Optuna trials for this study (default 30).")
    parser.add_argument("--folds", type=int, help="Expanding walk-forward validation folds (default 3).")
    parser.add_argument("--refresh", action="store_true", help="Refresh cached prices from Yahoo Finance.")
    parser.add_argument(
        "--reuse-panel", action="store_true",
        help="Reuse the existing full-universe feature panel and Optuna study; skip downloads and panel writes.",
    )
    parser.add_argument("--smoke", action="store_true", help="Run a tiny synthetic one-trial CUDA tuning smoke check.")
    return parser.parse_args()


def build_walk_forward_folds(samples: pd.DataFrame, n_folds: int, test_ratio: float = 0.15):
    """Create chronological folds and purge labels whose forward target crosses validation."""
    ordered_dates = np.array(sorted(pd.to_datetime(samples["Date"]).unique()))
    if len(ordered_dates) < max(60, n_folds * 30):
        raise ValueError(f"Only {len(ordered_dates)} unique sample dates; insufficient for {n_folds} folds.")
    test_start_idx = min(max(int(len(ordered_dates) * (1 - test_ratio)), 1), len(ordered_dates) - 1)
    tuning_dates = ordered_dates[:test_start_idx]
    blocks = [block for block in np.array_split(tuning_dates, n_folds + 1) if len(block)]
    if len(blocks) < n_folds + 1:
        raise ValueError("Not enough chronological dates to form the requested folds.")
    date_values = pd.to_datetime(samples["Date"]).to_numpy(dtype="datetime64[ns]")
    target_values = pd.to_datetime(samples["Target_Date"]).to_numpy(dtype="datetime64[ns]")
    folds = []
    for index in range(1, n_folds + 1):
        val_start = np.datetime64(pd.Timestamp(blocks[index][0]))
        val_end = np.datetime64(pd.Timestamp(blocks[index][-1]))
        train_mask = (date_values < val_start) & (target_values < val_start)
        val_mask = (date_values >= val_start) & (date_values <= val_end) & (target_values <= val_end)
        train_samples = samples.loc[train_mask].copy()
        val_samples = samples.loc[val_mask].copy()
        if train_samples.empty or val_samples.empty:
            raise ValueError(f"Walk-forward fold {index} has an empty training or validation block.")
        if train_samples["Target_Date"].max() >= val_samples["Date"].min():
            raise AssertionError(f"Fold {index} failed the forward-target purge.")
        folds.append({
            "id": index, "train": train_samples, "validation": val_samples,
            "scaler_cutoff": train_samples["Date"].max(),
            "validation_start": val_samples["Date"].min(),
            "validation_end": val_samples["Date"].max(),
        })
    return folds


def suggest_params(trial: optuna.Trial, config: dict) -> dict:
    space = config["search_space"]
    embed = trial.suggest_categorical("embed_dim", space["embed_dim"])
    valid_heads = [head for head in space["num_heads"] if embed % head == 0]
    if not valid_heads:
        raise ValueError(f"No valid attention head counts divide embed_dim={embed}.")
    # Optuna requires each categorical parameter to keep the same choices
    # throughout a persisted study. Do not condition this list on embed_dim.
    ff_choices = space["ff_dim"]
    dropout_min, dropout_max = space["dropout"]
    lr_min, lr_max = space["learning_rate"]
    wd_min, wd_max = space["weight_decay"]
    layers_min, layers_max = space["num_layers"]
    return {
        "embed_dim": embed,
        "num_heads": trial.suggest_categorical("num_heads", valid_heads),
        "ff_dim": trial.suggest_categorical("ff_dim", ff_choices),
        "num_layers": trial.suggest_int("num_layers", layers_min, layers_max),
        "dropout": trial.suggest_float("dropout", dropout_min, dropout_max),
        "learning_rate": trial.suggest_float("learning_rate", lr_min, lr_max, log=True),
        "batch_size": trial.suggest_categorical("batch_size", space["batch_size"]),
        "weight_decay": trial.suggest_float("weight_decay", wd_min, wd_max, log=True),
    }


def tune(data, folds, config: dict, logger: logging.Logger, trials: int, epochs: int, patience: int,
         storage_path: Path | None, study_name: str,
         best_params_path: Path | None = None, trials_csv_path: Path | None = None,
         run_metadata: dict | None = None):
    sampler = optuna.samplers.TPESampler(
        seed=int(config["seed"]),
        n_startup_trials=min(int(config.get("tpe_startup_trials", 20)), max(1, int(trials))),
    )
    if storage_path:
        storage_path.parent.mkdir(parents=True, exist_ok=True)
        storage = f"sqlite:///{storage_path.resolve().as_posix()}"
        study = optuna.create_study(
            study_name=study_name, storage=storage, load_if_exists=True,
            direction="minimize", sampler=sampler, pruner=optuna.pruners.NopPruner(),
        )
    else:
        study = optuna.create_study(
            study_name=study_name, direction="minimize", sampler=sampler,
            pruner=optuna.pruners.NopPruner(),
        )

    epoch_logger = setup_logging("nifty500_tuning_epochs")

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, config)
        fold_scores = []
        for fold in folds:
            seed_everything(int(config["seed"]) + trial.number * 100 + fold["id"])
            fold_scaler = scaler_for_cutoff(data, fold["scaler_cutoff"])
            try:
                result = fit_model(
                    data, fold["train"], fold["validation"], fold_scaler,
                    params, config, max_epochs=epochs, patience=patience,
                    logger=epoch_logger,
                )
            except NumericalInstabilityError as exc:
                logger.error(
                    "Trial %d fold %d failed numerically; marking only this trial failed. "
                    "params=%s error=%s", trial.number, fold["id"], params, exc,
                )
                raise
            metrics = result["val_metrics"]
            fold_scores.append(float(metrics["composite_score"]))
            trial.set_user_attr(f"fold_{fold['id']}_average_precision", metrics["average_precision"])
            trial.set_user_attr(f"fold_{fold['id']}_mae", metrics["mae"])
            trial.set_user_attr(f"fold_{fold['id']}_f1", metrics["event_f1"])
            logger.info("Trial %d fold %d score=%.5f AP=%.4f MAE=%.5f F1=%.4f",
                        trial.number, fold["id"], metrics["composite_score"],
                        metrics["average_precision"], metrics["mae"], metrics["event_f1"])
            del result
        return float(np.mean(fold_scores))

    def checkpoint(study, trial):
        if storage_path:
            if trials_csv_path:
                trials_csv_path.parent.mkdir(parents=True, exist_ok=True)
                study.trials_dataframe(attrs=("number", "value", "state", "params", "user_attrs")).to_csv(
                    trials_csv_path, index=False
                )
            complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
            if complete and best_params_path:
                best = study.best_trial
                metadata = {
                    "best_params": best.params,
                    "best_value": best.value,
                    "completed_trials": len(complete),
                    "target_total_trials": trials,
                    "study_name": study.study_name,
                    "updated_at": datetime.now().isoformat(timespec="seconds"),
                }
                metadata.update(run_metadata or {})
                best_params_path.parent.mkdir(parents=True, exist_ok=True)
                best_params_path.write_text(
                    json.dumps(metadata, indent=2), encoding="utf-8",
                )
        logger.info("Trial %d finished with state=%s value=%s",
                    trial.number, trial.state.name, trial.value)

    target_completed = int(trials)
    completed = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
    retry_allowance = max(
        0, int(config.get("max_extra_failed_trials", max(5, target_completed // 2)))
    )
    attempts_left = max(0, target_completed - completed) + retry_allowance
    attempts_made = 0
    logger.info(
        "Optuna study has %d completed trials; target=%d, extra numerical-failure allowance=%d. "
        "Pruning is disabled.", completed, target_completed, retry_allowance,
    )
    while completed < target_completed and attempts_made < attempts_left:
        batch = min(target_completed - completed, attempts_left - attempts_made)
        study.optimize(
            objective, n_trials=batch, n_jobs=1, callbacks=[checkpoint],
            gc_after_trial=True, show_progress_bar=False,
            catch=(NumericalInstabilityError,),
        )
        attempts_made += batch
        completed = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
        logger.info(
            "Tuning progress: %d/%d completed trials after %d new attempts.",
            completed, target_completed, attempts_made,
        )
    if completed < target_completed:
        total_failures = sum(t.state == optuna.trial.TrialState.FAIL for t in study.trials)
        raise RuntimeError(
            f"Reached the extra-trial safety limit with {completed}/{target_completed} "
            f"completed trials ({total_failures} failed trials recorded). The database was "
            "preserved; fix the remaining numerical issue and resume later."
        )
    if not any(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials):
        raise RuntimeError("No Optuna trial completed successfully; see logs/nifty500_tuning_epochs.log.")
    return study


def smoke(config: dict, logger: logging.Logger) -> None:
    smoke_config = dict(config)
    smoke_config["forecast_horizon"] = 5
    smoke_config["lookback"] = 24
    smoke_config["event_lookback"] = 40
    smoke_config["event_quantile"] = 0.88
    prices = make_synthetic_prices(tickers=8, days=240, seed=int(config["seed"]))
    panel = build_feature_panel(prices, smoke_config)
    data = make_sequence_data(panel, smoke_config)
    dates = np.array(sorted(pd.to_datetime(data.samples["Date"]).unique()))
    start, stop = dates[int(len(dates) * 0.64)], dates[int(len(dates) * 0.81)]
    train = data.samples[(data.samples["Date"] < start) & (data.samples["Target_Date"] < start)].copy()
    val = data.samples[(data.samples["Date"] >= start) & (data.samples["Date"] <= stop) &
                       (data.samples["Target_Date"] <= stop)].copy()
    if train["Target_Event"].nunique() < 2 or val.empty:
        raise RuntimeError("Synthetic smoke dataset did not produce enough event examples.")
    fold = [{"id": 1, "train": train, "validation": val,
             "scaler_cutoff": train["Date"].max(),
             "validation_start": val["Date"].min(), "validation_end": val["Date"].max()}]
    smoke_config["search_space"] = {
        "embed_dim": [32, 64], "num_heads": [2, 4], "ff_dim": [64, 128],
        "num_layers": [1, 2], "dropout": [0.1, 0.2],
        "learning_rate": [0.0005, 0.001], "batch_size": [16, 32],
        "weight_decay": [0.00001, 0.0001],
    }
    study = tune(data, fold, smoke_config, logger, trials=1, epochs=1, patience=1,
                 storage_path=None, study_name="nifty500_cuda_smoke")
    if study.best_trial.state != optuna.trial.TrialState.COMPLETE:
        raise RuntimeError("Optuna smoke trial did not complete.")
    logger.info("Synthetic CUDA tuning smoke passed: score=%.5f", study.best_value)


def main() -> int:
    args = parse_args()
    config = load_config()
    ensure_directories()
    logger = setup_logging("nifty500_preprocess_tuning")
    from project_core import require_cuda
    device = require_cuda(config.get("require_gpu_name", "RTX 3050"))
    logger.info("Tuning execution device: %s", torch_device_name(device))
    seed_everything(int(config["seed"]))
    if args.smoke:
        smoke(config, logger)
        return 0

    start = args.start or config["start_date"]
    end = args.end or (pd.Timestamp.today().normalize() + pd.Timedelta(days=1)).date().isoformat()
    if args.tickers:
        tickers = [value.strip() for value in args.tickers.split(",") if value.strip()]
        from project_core import normalize_ticker
        tickers = [normalize_ticker(t) for t in tickers]
    else:
        tickers = load_constituents()
    if args.max_tickers:
        tickers = tickers[:max(1, args.max_tickers)]
    pilot = bool(args.tickers or args.max_tickers)
    n_folds = args.folds or int(config["walk_forward_folds"])
    if args.reuse_panel and (pilot or args.start or args.end or args.refresh):
        raise ValueError("--reuse-panel is for the existing full-universe run; omit ticker/date/refresh overrides.")
    if args.reuse_panel:
        study_path = DATA_DIR / "nifty500_optuna.sqlite3"
        if not PANEL_PATH.exists():
            raise FileNotFoundError(f"Cannot reuse panel; not found: {PANEL_PATH}")
        if not study_path.exists():
            raise FileNotFoundError(f"Cannot resume tuning; Optuna database not found: {study_path}")
        storage_uri = f"sqlite:///{study_path.resolve().as_posix()}"
        study_prefix = STUDY_NAME_PREFIX
        matching_studies = [
            summary.study_name for summary in optuna.get_all_study_summaries(storage=storage_uri)
            if summary.study_name.startswith(study_prefix)
        ]
        if not matching_studies:
            raise RuntimeError(
                f"No saved full-universe Optuna study was found in {study_path}. "
                "No existing data was changed."
            )
        signatures = {name.removeprefix(study_prefix).split("_", 1)[0] for name in matching_studies}
        if len(signatures) != 1:
            raise RuntimeError(
                f"The Optuna database contains multiple dataset signatures: {sorted(signatures)}. "
                "Select the intended dataset study before resuming; no existing data was changed."
            )
        signature = next(iter(signatures))
        study_name = study_name_for_signature(signature, n_folds)
        run_data_dir = DATA_DIR
        run_artifacts_dir = ARTIFACTS_DIR
        panel_path = PANEL_PATH
        trials_path = run_data_dir / trial_export_name(n_folds)
        best_params_path = run_artifacts_dir / "best_hyperparameters.json"
        summary_path = run_artifacts_dir / "preprocessing_summary.json"
        panel = pd.read_parquet(panel_path)
        required_columns = set(config["feature_columns"]) | {
            "Date", "Ticker", "Open", "High", "Low", "Close", "Volume",
            "Target_Return", "Target_Event", "Target_Date",
        }
        missing_columns = sorted(required_columns - set(panel.columns))
        if missing_columns:
            raise ValueError(f"Saved feature panel is missing columns: {missing_columns}")
        prices = panel[["Date", "Ticker", "Open", "High", "Low", "Close", "Volume"]]
        report_path = DATA_DIR / "download_report.csv"
        report = pd.read_csv(report_path) if report_path.exists() else pd.DataFrame(columns=["Ticker", "Status"])
        logger.info(
            "Reusing saved feature panel %s (%s rows); downloads and panel writes are disabled.",
            panel_path, f"{len(panel):,}",
        )
        if study_name in matching_studies:
            logger.info("Resuming versioned Optuna study %s.", study_name)
        else:
            logger.info(
                "Starting versioned Optuna study %s; prior study history remains unchanged.",
                study_name,
            )
    else:
        signature_payload = {
            "tickers": sorted(tickers), "start": start, "end": end,
            "forecast_horizon": int(config["forecast_horizon"]),
            "lookback": int(config["lookback"]),
            "event_lookback": int(config["event_lookback"]),
            "event_quantile": float(config["event_quantile"]),
        }
        signature = hashlib.sha256(
            json.dumps(signature_payload, sort_keys=True).encode("utf-8")
        ).hexdigest()[:12]
        run_data_dir = DATA_DIR / "pilots" / signature if pilot else DATA_DIR
        run_artifacts_dir = ARTIFACTS_DIR / "pilots" / signature if pilot else ARTIFACTS_DIR
        panel_path = run_data_dir / "featured_panel.parquet"
        trials_path = run_data_dir / trial_export_name(n_folds)
        study_path = run_data_dir / "nifty500_optuna.sqlite3"
        best_params_path = run_artifacts_dir / "best_hyperparameters.json"
        summary_path = run_artifacts_dir / "preprocessing_summary.json"
        study_name = study_name_for_signature(signature, n_folds)
        logger.info("Preparing %d ticker symbols from %s through %s (end exclusive).", len(tickers), start, end)
        prices, report = download_prices(
            tickers, start, end, logger, allow_stale_cache=not args.refresh,
        )
        panel = build_feature_panel(prices, config)
        panel_path.parent.mkdir(parents=True, exist_ok=True)
        panel.to_parquet(panel_path, index=False)
        logger.info("Saved feature panel %s (%s rows).", panel_path, f"{len(panel):,}")

    panel_path = run_data_dir / "featured_panel.parquet"
    data = make_sequence_data(panel, config)
    event_rate = float(data.samples["Target_Event"].mean())
    panel_action = "Loaded" if args.reuse_panel else "Saved"
    logger.info("%s feature panel %s (%s rows); sequence samples=%s event rate=%.3f%%",
                panel_action, panel_path, f"{len(panel):,}",
                f"{len(data.samples):,}", 100 * event_rate)
    folds = build_walk_forward_folds(
        data.samples, n_folds,
        test_ratio=1 - float(config["train_ratio"]) - float(config["validation_ratio"]),
    )
    fold_summary = [{
        "fold": fold["id"], "train_rows": len(fold["train"]), "val_rows": len(fold["validation"]),
        "train_anchor_end": str(fold["train"]["Date"].max().date()),
        "train_target_end": str(fold["train"]["Target_Date"].max().date()),
        "validation_start": str(fold["validation_start"].date()),
        "validation_end": str(fold["validation_end"].date()),
        "event_rate": float(fold["validation"]["Target_Event"].mean()),
    } for fold in folds]
    n_trials = args.trials or int(config["n_trials"])
    study = tune(
        data, folds, config, logger, trials=n_trials,
        epochs=int(config["tuning_epochs"]), patience=int(config["tuning_patience"]),
        storage_path=study_path,
        study_name=study_name,
        best_params_path=best_params_path,
        trials_csv_path=trials_path,
        run_metadata={"dataset_signature": signature, "pilot_run": pilot,
                      "ticker_count": len(tickers), "start_date": start, "end_date_exclusive": end,
                      "tpe_startup_trials": int(config.get("tpe_startup_trials", 20)),
                      "search_space": config["search_space"]},
    )
    summary = {
        "source_tickers": len(tickers), "downloaded_tickers": int(prices["Ticker"].nunique()),
        "failed_tickers": report.loc[report["Status"] == "failed", "Ticker"].tolist(),
        "price_rows": len(prices), "feature_rows": len(panel), "sequence_rows": len(data.samples),
        "event_rate": event_rate, "horizon_sessions": int(config["forecast_horizon"]),
        "event_label": "abs(forward return) >= trailing absolute log-return quantile * sqrt(horizon)",
        "walk_forward_folds": fold_summary, "test_period_excluded_from_tuning": True,
        "scaler_policy": "fit separately per fold using input rows no later than the last training anchor",
        "best_params": study.best_params, "best_value": study.best_value,
        "completed_trials": sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials),
        "dataset_signature": signature, "pilot_run": pilot,
        "panel_path": str(panel_path), "study_path": str(study_path),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Tuning complete. Best composite validation score %.5f; parameters: %s",
                study.best_value, study.best_params)
    logger.info("Saved hyperparameters to %s", best_params_path)
    return 0


def torch_device_name(device) -> str:
    import torch
    return torch.cuda.get_device_name(device)


if __name__ == "__main__":
    raise SystemExit(main())
