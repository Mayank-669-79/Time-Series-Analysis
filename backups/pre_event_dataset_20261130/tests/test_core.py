from __future__ import annotations

import json
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
PROJECT_ROOT = Path(__file__).resolve().parents[1]

from project_core import (  # noqa: E402
    FEATURE_COLUMNS, NumericalInstabilityError, amp_settings, build_feature_panel, make_sequence_data,
    load_config, make_synthetic_prices, normalize_ticker, scaler_for_cutoff,
)


def small_config():
    return {
        "forecast_horizon": 5,
        "lookback": 24,
        "event_lookback": 40,
        "event_quantile": 0.88,
        "feature_columns": FEATURE_COLUMNS,
    }


def test_features_and_targets_are_forward_aligned():
    prices = make_synthetic_prices(tickers=6, days=220, seed=777)
    panel = build_feature_panel(prices, small_config())
    sample = panel.loc[panel["Ticker"] == panel["Ticker"].iloc[0]].sort_values("Date").reset_index(drop=True)
    index = 100
    assert sample.loc[index, "Target_Date"] > sample.loc[index, "Date"]
    expected = sample.loc[index + 5, "Close"] / sample.loc[index, "Close"] - 1
    assert np.isclose(sample.loc[index, "Target_Return"], expected)
    assert sample["Target_Event"].iloc[-5:].isna().all()
    assert set(sample["Target_Event"].dropna().unique()).issubset({0.0, 1.0})


def test_sequences_and_scaler_use_only_pre_cutoff_rows():
    prices = make_synthetic_prices(tickers=6, days=220, seed=778)
    panel = build_feature_panel(prices, small_config())
    data = make_sequence_data(panel, small_config())
    assert len(data.samples) > 1000
    assert data.samples["Target_Event"].nunique() == 2
    cutoff = pd.Timestamp(data.samples["Date"].sort_values().iloc[len(data.samples) // 2])
    scaler = scaler_for_cutoff(data, cutoff)
    rows = []
    for ticker, frame in panel.groupby("Ticker"):
        features = frame.loc[pd.to_datetime(frame["Date"]) <= cutoff, FEATURE_COLUMNS].to_numpy(float)
        rows.append(features[np.isfinite(features).all(axis=1)])
    expected_mean = np.concatenate(rows, axis=0).mean(axis=0)
    assert np.allclose(scaler.mean_, expected_mean)


def test_ticker_normalization():
    assert normalize_ticker(" tcs ") == "TCS.NS"
    assert normalize_ticker("RELIANCE.NS") == "RELIANCE.NS"


def test_amp_prefers_bfloat16_on_supported_cuda_gpu():
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        return
    amp, dtype, use_grad_scaler = amp_settings(torch.device("cuda"), enabled=True)
    assert amp is True
    assert dtype is torch.bfloat16
    assert use_grad_scaler is False


def _load_script_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_walk_forward_folds_purge_forward_targets():
    prices = make_synthetic_prices(tickers=6, days=240, seed=779)
    panel = build_feature_panel(prices, small_config())
    data = make_sequence_data(panel, small_config())
    module = _load_script_module("preprocess_tune", "01_preprocess_tune.py")
    folds = module.build_walk_forward_folds(data.samples, n_folds=2, test_ratio=0.15)
    assert len(folds) == 2
    for fold in folds:
        assert fold["train"]["Date"].max() < fold["validation"]["Date"].min()
        assert fold["train"]["Target_Date"].max() < fold["validation"]["Date"].min()


def test_final_split_keeps_validation_and_test_out_of_training_targets():
    prices = make_synthetic_prices(tickers=6, days=240, seed=780)
    panel = build_feature_panel(prices, small_config())
    data = make_sequence_data(panel, small_config())
    module = _load_script_module("train_transformer", "02_train_transformer.py")
    train, validation, test, _, _ = module.chronological_split(data.samples, 0.7, 0.15)
    assert train["Target_Date"].max() < validation["Date"].min()
    assert validation["Target_Date"].max() < test["Date"].min()


def test_optuna_search_space_uses_configured_feedforward_choices():
    import optuna
    module = _load_script_module("preprocess_tune_search", "01_preprocess_tune.py")
    config = load_config()
    captured = {}

    def objective(trial):
        captured.update(module.suggest_params(trial, config))
        return 0.0

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=1)
    assert captured["ff_dim"] in config["search_space"]["ff_dim"]
    assert captured["embed_dim"] % captured["num_heads"] == 0


def test_revised_search_uses_new_study_name_for_categorical_space():
    import optuna
    from optuna.distributions import CategoricalDistribution, check_distribution_compatibility
    module = _load_script_module("preprocess_tune_versioned_study", "01_preprocess_tune.py")
    signature = "7201993247aa"
    old_name = f"{module.STUDY_NAME_PREFIX}{signature}"
    new_name = module.study_name_for_signature(signature, n_folds=1)
    assert new_name == f"{old_name}_{module.SEARCH_SPACE_VERSION}_folds1"
    assert module.trial_export_name(1) == "optuna_trials_search_v3_folds1.csv"
    assert load_config()["walk_forward_folds"] == 1
    old_space = CategoricalDistribution(choices=[32, 64, 96])
    revised_space = CategoricalDistribution(choices=[32, 64, 96, 128])
    try:
        check_distribution_compatibility(old_space, revised_space)
    except ValueError:
        pass
    else:
        raise AssertionError("Optuna should reject changing a persisted categorical choice set.")
    assert optuna.create_study(study_name=new_name).study_name == new_name


def test_feedforward_categorical_choices_are_fixed_across_model_widths():
    import optuna
    module = _load_script_module("preprocess_tune_fixed_ff_choices", "01_preprocess_tune.py")
    config = load_config()

    class CaptureTrial:
        def __init__(self, embed_dim):
            self.embed_dim = embed_dim
            self.categorical_choices = {}

        def suggest_categorical(self, name, choices):
            self.categorical_choices[name] = tuple(choices)
            return self.embed_dim if name == "embed_dim" else choices[0]

        def suggest_int(self, name, low, high):
            return low

        def suggest_float(self, name, low, high, **kwargs):
            return low

    narrow = CaptureTrial(embed_dim=32)
    wide = CaptureTrial(embed_dim=128)
    module.suggest_params(narrow, config)
    module.suggest_params(wide, config)
    assert narrow.categorical_choices["ff_dim"] == tuple(config["search_space"]["ff_dim"])
    assert wide.categorical_choices["ff_dim"] == narrow.categorical_choices["ff_dim"]
    assert wide.categorical_choices["num_heads"] == narrow.categorical_choices["num_heads"]

    study = optuna.create_study(direction="minimize")
    fixed_values = {
        "num_heads": 2, "ff_dim": 64, "num_layers": 1,
        "dropout": 0.1, "learning_rate": 0.0005,
        "batch_size": 16, "weight_decay": 0.00001,
    }
    for embed_dim in (32, 128):
        study.enqueue_trial({"embed_dim": embed_dim, **fixed_values})
        study.optimize(
            lambda trial: float(module.suggest_params(trial, config)["ff_dim"]),
            n_trials=1,
        )
    assert [trial.state.name for trial in study.trials] == ["COMPLETE", "COMPLETE"]


def test_tuning_retries_a_numerically_failed_trial(monkeypatch):
    import logging
    module = _load_script_module("preprocess_tune_retry", "01_preprocess_tune.py")
    calls = {"fit": 0}
    logger = logging.getLogger("test_tuning_retries_a_numerically_failed_trial")
    logger.addHandler(logging.NullHandler())
    monkeypatch.setattr(module, "setup_logging", lambda name: logger)
    monkeypatch.setattr(module, "scaler_for_cutoff", lambda data, cutoff: None)
    monkeypatch.setattr(module, "seed_everything", lambda seed: None)

    def fake_fit_model(*args, **kwargs):
        calls["fit"] += 1
        if calls["fit"] == 1:
            raise NumericalInstabilityError("synthetic non-finite loss")
        return {"val_metrics": {
            "composite_score": 0.5, "average_precision": 0.2,
            "mae": 0.1, "event_f1": 0.3,
        }}

    monkeypatch.setattr(module, "fit_model", fake_fit_model)
    config = {
        "seed": 7, "tpe_startup_trials": 1, "max_extra_failed_trials": 1,
        "search_space": {
            "embed_dim": [32], "num_heads": [2], "ff_dim": [64],
            "num_layers": [1, 2], "dropout": [0.1, 0.2],
            "learning_rate": [0.0005, 0.001], "batch_size": [16],
            "weight_decay": [0.00001, 0.0001],
        },
    }
    samples = pd.DataFrame({"Date": [pd.Timestamp("2020-01-01")]})
    folds = [{"id": 1, "train": samples, "validation": samples,
              "scaler_cutoff": pd.Timestamp("2020-01-01")}]
    study = module.tune(
        data=None, folds=folds, config=config, logger=logger,
        trials=1, epochs=1, patience=1, storage_path=None,
        study_name="test_numerical_retry",
    )
    assert [trial.state.name for trial in study.trials] == ["FAIL", "COMPLETE"]
    assert calls["fit"] == 2

