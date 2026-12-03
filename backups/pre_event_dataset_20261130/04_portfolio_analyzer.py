from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from project_core import (
    ARTIFACTS_DIR, build_feature_panel, download_prices, load_bundle, load_config,
    normalize_ticker, predict_latest, setup_logging,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Enter portfolio quantities and estimate future price-movement events and returns.")
    parser.add_argument("--positions", help='Holdings such as "RELIANCE=10,TCS=5,INFY=8" (share quantities).')
    parser.add_argument("--holdings", help="CSV containing Ticker and Quantity columns.")
    parser.add_argument("--output", default="artifacts/portfolio_forecast.csv")
    return parser.parse_args()


def parse_positions(text: str) -> dict[str, float]:
    holdings: dict[str, float] = {}
    for item in text.split(","):
        if not item.strip():
            continue
        if "=" not in item:
            raise ValueError(f"Expected TICKER=QUANTITY, got {item!r}.")
        ticker_text, quantity_text = item.split("=", 1)
        ticker = normalize_ticker(ticker_text)
        quantity = float(quantity_text)
        if not np.isfinite(quantity) or quantity <= 0:
            raise ValueError(f"Quantity for {ticker} must be a finite number greater than zero.")
        holdings[ticker] = holdings.get(ticker, 0.0) + quantity
    if not holdings:
        raise ValueError("Enter at least one stock holding.")
    return holdings


def load_holdings(args: argparse.Namespace) -> dict[str, float]:
    if args.holdings:
        frame = pd.read_csv(args.holdings)
        columns = {c.strip().casefold(): c for c in frame.columns}
        if "ticker" not in columns or not ("quantity" in columns or "shares" in columns):
            raise ValueError("Holdings CSV needs Ticker and Quantity (or Shares) columns.")
        quantity_column = columns.get("quantity", columns.get("shares"))
        result = {}
        for _, row in frame.iterrows():
            ticker = normalize_ticker(row[columns["ticker"]])
            quantity = float(row[quantity_column])
            if not np.isfinite(quantity) or quantity <= 0:
                raise ValueError(f"Quantity for {ticker} must be greater than zero.")
            result[ticker] = result.get(ticker, 0.0) + quantity
        if not result:
            raise ValueError("No holdings were found in the CSV.")
        return result
    positions = args.positions
    if not positions:
        positions = input("Enter holdings as TICKER=shares, separated by commas: ").strip()
    return parse_positions(positions)


def main() -> int:
    args = parse_args()
    holdings = load_holdings(args)
    config = load_config()
    logger = setup_logging("nifty500_portfolio_analyzer")
    model, bundle, device = load_bundle(ARTIFACTS_DIR / "nifty500_transformer.pt", config)
    start = config["start_date"]
    end = (pd.Timestamp.today().normalize() + pd.Timedelta(days=1)).date().isoformat()
    prices, download_report = download_prices(list(holdings), start, end, logger)
    panel = build_feature_panel(prices, config)
    rows = []
    historical_values = []
    for ticker, quantity in holdings.items():
        history = prices.loc[prices["Ticker"] == ticker].sort_values("Date")
        features = panel.loc[panel["Ticker"] == ticker]
        if history.empty:
            logger.warning("No valid history for %s; skipping holding.", ticker)
            continue
        prediction = predict_latest(model, bundle, features, device)
        close = float(history["Close"].iloc[-1])
        market_value = quantity * close
        expected_pnl = market_value * prediction["predicted_return"]
        rows.append({
            "Ticker": ticker,
            "Shares": quantity,
            "Latest_Close": close,
            "Current_Value": market_value,
            **prediction,
            "Expected_Return_Percent": prediction["predicted_return"] * 100,
            "Expected_PnL": expected_pnl,
            "Estimated_Value_At_Horizon": market_value + expected_pnl,
            "Event_Flag": "Elevated proxy probability" if prediction["predicted_event"] else "Below validation threshold",
        })
        historical_values.append(history.set_index("Date")["Close"].rename(ticker) * quantity)
    if not rows:
        raise RuntimeError("No portfolio holding could be analyzed. Check symbols and downloaded price history.")
    forecast = pd.DataFrame(rows)
    total_value = float(forecast["Current_Value"].sum())
    forecast["Portfolio_Weight_Percent"] = forecast["Current_Value"] / total_value * 100
    forecast["Contribution_To_Expected_PnL"] = forecast["Expected_PnL"]
    expected_portfolio_return = float(forecast["Expected_PnL"].sum() / total_value)
    values = pd.concat(historical_values, axis=1).sort_index().ffill().dropna(how="any").sum(axis=1)
    daily_returns = values.pct_change().dropna()
    annualized_volatility = float(daily_returns.std(ddof=1) * np.sqrt(252)) if len(daily_returns) > 1 else float("nan")
    max_drawdown = float((values / values.cummax() - 1).min()) if len(values) else float("nan")
    summary = {
        "holdings_analyzed": len(forecast),
        "current_market_value": total_value,
        "expected_portfolio_return_percent": expected_portfolio_return * 100,
        "expected_portfolio_pnl": float(forecast["Expected_PnL"].sum()),
        "annualized_historical_volatility_percent": annualized_volatility * 100,
        "historical_max_drawdown_percent": max_drawdown * 100,
        "forecast_horizon_sessions": int(bundle["forecast_horizon"]),
        "estimated_horizon_end_is_business_day_approximation": True,
        "gpu": __import__("torch").cuda.get_device_name(device),
        "caveat": "Events are unusual price-movement proxies, not actual news or known future catalysts.",
    }
    output_path = (ARTIFACTS_DIR.parent / args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    forecast.sort_values("Current_Value", ascending=False).to_csv(output_path, index=False)
    summary_path = output_path.with_name(output_path.stem + "_summary.json")
    summary_path.write_text(__import__("json").dumps(summary, indent=2), encoding="utf-8")
    logger.info("Portfolio value=%.2f; expected horizon return=%.3f%%; expected P&L=%.2f",
                total_value, expected_portfolio_return * 100, forecast["Expected_PnL"].sum())
    logger.info("Portfolio outputs: %s and %s; download statuses=%s", output_path, summary_path,
                download_report["Status"].value_counts().to_dict())
    print(forecast.sort_values("Event_Probability", ascending=False).to_string(index=False))
    print("\nPortfolio estimate:")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
