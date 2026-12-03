from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
import torch

from project_core import (
    ARTIFACTS_DIR, PANEL_PATH, ROOT, build_feature_panel, download_prices, load_bundle,
    load_config, normalize_ticker, predict_latest, setup_logging,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Estimate each requested stock's next five-session event probability and return.")
    parser.add_argument("--tickers", help="Comma-separated symbols; by default predict all stocks in the saved Nifty 500 panel.")
    parser.add_argument("--output", default="artifacts/future_predictions.csv", help="Output CSV path (relative to project folder by default).")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config()
    logger = setup_logging("nifty500_future_prediction")
    model, bundle, device = load_bundle(ARTIFACTS_DIR / "nifty500_transformer.pt", config)
    if args.tickers:
        tickers = [normalize_ticker(t) for t in args.tickers.split(",") if t.strip()]
    else:
        if not PANEL_PATH.exists():
            raise FileNotFoundError("Feature panel not found. Run 01_preprocess_tune.py first.")
        panel = pd.read_parquet(PANEL_PATH)
        tickers = sorted(panel["Ticker"].dropna().unique())
    if not tickers:
        raise ValueError("No ticker symbols were selected.")
    start = config["start_date"]
    end = (pd.Timestamp.today().normalize() + pd.Timedelta(days=1)).date().isoformat()
    prices, report = download_prices(tickers, start, end, logger)
    feature_panel = build_feature_panel(prices, config)
    rows = []
    failures = []
    for ticker, frame in feature_panel.groupby("Ticker", sort=True):
        try:
            prediction = predict_latest(model, bundle, frame, device)
            close = float(frame.sort_values("Date")["Close"].iloc[-1])
            rows.append({
                "Ticker": ticker,
                "Current_Close": close,
                **prediction,
                "Expected_Return_Percent": prediction["predicted_return"] * 100,
                "Interpretation": "price-movement proxy; not a dated news event",
            })
        except Exception as exc:
            failures.append({"Ticker": ticker, "Reason": str(exc)})
            logger.warning("Prediction skipped for %s: %s", ticker, exc)
    if not rows:
        raise RuntimeError("No ticker produced a prediction. Review history length and the download report.")
    output = pd.DataFrame(rows).sort_values(["predicted_event", "event_probability"], ascending=[False, False])
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = ROOT / output_path
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    if failures:
        pd.DataFrame(failures).to_csv(ARTIFACTS_DIR / "prediction_failures.csv", index=False)
    logger.info("Saved %d predictions to %s; failed symbols=%d; run device=%s",
                len(output), output_path, len(failures), torch.cuda.get_device_name(device))
    logger.info("Price download statuses: %s", report["Status"].value_counts().to_dict())
    print(output.head(30).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
