from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import torch

from event_core import (
    EventDataset, EventReturnTransformer, build_event_dataset, category_group,
    direction_metrics, event_date_sample_weights, outer_split, rolling_validation_splits,
    neutral_band_from_training, return_classes, INDEX_ASSET,
)


def _toy_data():
    dates = pd.bdate_range("2020-01-01", periods=240)
    step = np.arange(len(dates), dtype=float)
    index_close = 1000.0 * np.exp(0.0002 * step + 0.001 * np.sin(step / 4))
    stock_close = 200.0 * np.exp(0.0003 * step + 0.004 * np.sin(step / 7))

    def prices(ticker: str, close: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame({
            "Date": dates,
            "Ticker": ticker,
            "Open": close * 0.999,
            "High": close * 1.002,
            "Low": close * 0.998,
            "Close": close,
            "Volume": np.full(len(close), 100000.0),
        })

    event_rows = []
    for number, index in enumerate(range(40, 205, 7)):
        event_rows.append({
            "event_date": dates[index],
            "event_name": f"Domestic policy announcement {number}",
            "category": "Politics / policy",
            "data_status": "verified toy observation",
        })
    event_rows.append({
        "event_date": dates[112],
        "event_name": "ABC quarterly results announced",
        "category": "Corporate earnings / results",
        "data_status": "verified toy observation",
    })
    events = pd.DataFrame(event_rows)
    constituents = pd.DataFrame([{
        "Company_Name": "ABC Limited", "Symbol": "ABC", "Ticker": "ABC.NS",
    }])
    return dates, events, constituents, {
        "^NSEI": prices("^NSEI", index_close),
        "ABC.NS": prices("ABC.NS", stock_close),
    }


def test_category_rules_separate_tax_from_earnings():
    assert category_group("Fiscal policy / corporate earnings", "Corporate tax rate cut") == "budget_fiscal"
    assert category_group("Corporate earnings / results", "ABC Q4 results") == "corporate_earnings"
    assert category_group("Monetary policy / rates", "RBI policy meeting") == "monetary_policy"


def test_event_returns_use_forward_prices_and_retain_audit_rows(tmp_path, monkeypatch):
    dates, events, constituents, prices = _toy_data()
    monkeypatch.setattr("event_core.EVENT_DIR", tmp_path)
    config = {"lookback": 30, "forecast_horizon": 5}
    logger = logging.getLogger("event-test")
    data = build_event_dataset(events, prices, constituents, config, logger)

    corporate_date = dates[112].date().isoformat()
    match = data.sample_frame[
        (data.sample_frame["event_date"] == corporate_date) &
        (data.sample_frame["instrument"] == "ABC")
    ].iloc[0]
    position = int(np.where(dates == pd.Timestamp(match["Effective_Market_Date"]))[0][0])
    expected = prices["ABC.NS"]["Close"].iloc[position + 5] / prices["ABC.NS"]["Close"].iloc[position] - 1
    assert np.isclose(match["Target_Return_Pct"] / 100, expected)
    assert np.isfinite(match["Target_Return_Pct"])
    expected_market = prices["^NSEI"]["Close"].iloc[position + 5] / prices["^NSEI"]["Close"].iloc[position] - 1
    assert np.isclose(match["Market_Return_5_Session_Pct"] / 100, expected_market)
    assert np.isclose(match["Excess_Return_5_Session_Pct"] / 100, expected - expected_market)
    observation = data.observations[
        (data.observations["Event_Date"] == corporate_date) &
        (data.observations["Instrument"] == "ABC")
    ].iloc[0]
    assert np.isfinite(observation["Return_1_Session_Pct"])
    assert len(data.features) == len(data.sample_frame)
    assert data.features.shape[1:] == (30, 21)
    assert "expected_nifty_direction" not in data.sample_frame.columns


def test_outer_split_is_chronological_and_purges_crossing_targets(tmp_path, monkeypatch):
    dates, events, constituents, prices = _toy_data()
    monkeypatch.setattr("event_core.EVENT_DIR", tmp_path)
    data = build_event_dataset(events, prices, constituents, {"lookback": 30, "forecast_horizon": 5},
                              logging.getLogger("split-test"))
    train_idx, test_idx, boundary, unique_dates = outer_split(data, 0.7)
    assert len(unique_dates) > 12
    assert pd.to_datetime(data.event_dates[train_idx]).max() < boundary
    assert pd.to_datetime(data.target_end_dates[train_idx]).max() < boundary
    assert pd.to_datetime(data.event_dates[test_idx]).min() >= boundary
    assert 0.65 < len(set(data.event_dates[train_idx])) / len(unique_dates) < 0.75


def test_date_weights_equalize_expanded_event_dates():
    weights = event_date_sample_weights(np.array(["d1", "d1", "d1", "d2"]))
    assert np.isclose(weights[:3].sum(), weights[3])
    assert np.isclose(weights.mean(), 1.0)


def test_direction_metrics_report_row_and_event_date_scores():
    predicted = np.array([0, 1, 2, 2, 2])
    logits = np.eye(3)[predicted]
    actual = np.array([-0.02, 0.0, 0.02, -0.01, 0.01])
    dates = np.array(["d1", "d1", "d1", "d2", "d2"])
    metrics = direction_metrics(logits, actual, dates, neutral_band=0.005)
    assert np.isclose(metrics["direction_hit_rate"], 0.8)
    assert np.isclose(metrics["date_weighted_direction_hit_rate"], 0.75)
    assert "balanced_direction_accuracy" in metrics
    assert np.isclose(metrics["neutral_samples"], 1)


def test_transformer_has_market_excess_and_three_class_outputs():
    model = EventReturnTransformer(
        feature_count=21, category_count=3, asset_count=4,
        embed_dim=16, num_heads=4, ff_dim=32, num_layers=1, dropout=0.1,
    )
    market, excess, direction_logits = model(
        torch.zeros(2, 30, 21), torch.zeros(2, dtype=torch.long), torch.zeros(2, dtype=torch.long)
    )
    assert market.shape == (2,)
    assert excess.shape == (2,)
    assert direction_logits.shape == (2, 3)


def test_rolling_validation_has_expanding_purged_dates():
    dates = pd.date_range("2020-01-01", periods=60, freq="7D")
    sample_dates = np.repeat(dates.strftime("%Y-%m-%d").to_numpy(), 2)
    event_ids = np.repeat(np.arange(len(dates)).astype(str), 2)
    instruments = np.tile([INDEX_ASSET, "ABC"], len(dates))
    indices = np.arange(len(sample_dates))
    data = EventDataset(
        features=np.zeros((len(indices), 3, 2), dtype=np.float32),
        category_ids=np.zeros(len(indices), dtype=np.int64),
        asset_ids=np.tile([0, 1], len(dates)),
        targets=np.zeros(len(indices), dtype=np.float32),
        market_targets=np.zeros(len(indices), dtype=np.float32),
        excess_targets=np.tile([0.0, 0.01], len(dates)).astype(np.float32),
        event_dates=sample_dates,
        target_end_dates=(pd.to_datetime(sample_dates) + pd.Timedelta(days=3)).strftime("%Y-%m-%d").to_numpy(),
        event_ids=event_ids, event_names=np.full(len(indices), "Event"),
        category_names=np.full(len(indices), "Other"), category_groups=np.full(len(indices), "other"),
        instruments=instruments, assets=[INDEX_ASSET, "ABC"], categories=["other"],
        observations=pd.DataFrame(), sample_frame=pd.DataFrame(),
    )
    folds = rolling_validation_splits(data, indices, n_splits=3, min_training_dates=12)
    assert len(folds) == 3
    for train_idx, validation_idx, start, _ in folds:
        boundary = pd.Timestamp(start)
        assert pd.to_datetime(data.event_dates[train_idx]).max() < boundary
        assert pd.to_datetime(data.target_end_dates[train_idx]).max() < boundary
        assert pd.to_datetime(data.event_dates[validation_idx]).min() >= boundary
        assert any(data.instruments[validation_idx] != INDEX_ASSET)
