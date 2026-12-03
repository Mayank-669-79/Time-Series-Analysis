from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from event_core import (
    ARTIFACTS_DIR, INDEX_ASSET, INDEX_SYMBOL, load_bundle, load_config, load_prices,
    setup_logging, predict_event,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Forecast observed five-session returns for a supplied future event."
    )
    parser.add_argument("--event-date", help="Custom future event date, YYYY-MM-DD.")
    parser.add_argument("--event-name", help="Name/description for a custom event.")
    parser.add_argument("--category", help="Event category, e.g. Monetary policy / rates.")
    parser.add_argument("--ticker", help="Optional affected Nifty 50 ticker for a company-specific event.")
    parser.add_argument("--tickers", help="Optional comma-separated Nifty 50 symbols to forecast.")
    parser.add_argument(
        "--events-file", type=Path,
        help="CSV with event_date,event_name,category and optional affected_ticker columns.",
    )
    parser.add_argument("--output", type=Path, default=ARTIFACTS_DIR / "future_event_forecasts.csv")
    parser.add_argument("--use-cache", action="store_true", help="Use local price files without refreshing.")
    return parser.parse_args()


def _column_map(frame: pd.DataFrame) -> dict[str, str]:
    return {str(column).strip().casefold(): column for column in frame.columns}


def _read_events(args: argparse.Namespace) -> pd.DataFrame:
    if args.event_date:
        if not args.event_name or not args.category:
            raise ValueError("A custom event needs --event-name and --category as well as --event-date.")
        return pd.DataFrame([{
            "event_date": args.event_date, "event_name": args.event_name,
            "category": args.category, "affected_ticker": args.ticker or "",
        }])
    path = args.events_file
    if path is None:
        from event_core import FUTURE_EVENTS_PATH
        path = FUTURE_EVENTS_PATH
    if not path.exists():
        raise FileNotFoundError(f"Future event list not found: {path}")
    frame = pd.read_csv(path)
    columns = _column_map(frame)
    required = {"event_date", "event_name", "category"}
    if not required.issubset(columns):
        raise ValueError("Future event CSV must contain event_date,event_name,category.")
    result = pd.DataFrame({
        "event_date": frame[columns["event_date"]],
        "event_name": frame[columns["event_name"]],
        "category": frame[columns["category"]],
        "affected_ticker": frame[columns["affected_ticker"]] if "affected_ticker" in columns else "",
    })
    return result.dropna(subset=["event_date", "event_name", "category"])


def _normalize_tickers(text: str | None, model_assets: list[str]) -> list[str] | None:
    if not text:
        return None
    selected = []
    for token in text.split(","):
        asset = token.strip().upper().removesuffix(".NS")
        if asset not in model_assets:
            raise ValueError(f"{token.strip()} is not in the saved current Nifty 50 model universe.")
        selected.append(asset)
    return list(dict.fromkeys(selected))


def main() -> int:
    args = parse_args()
    config = load_config()
    logger = setup_logging("nifty50_future_event_prediction")
    model, bundle, device = load_bundle(ARTIFACTS_DIR / "nifty50_event_transformer.pt", config)
    events = _read_events(args)
    model_assets = bundle["assets"]
    restricted = _normalize_tickers(args.tickers, model_assets)
    normalized = []
    symbols_needed = {INDEX_SYMBOL}
    for _, event in events.iterrows():
        event_date = pd.Timestamp(event["event_date"]).date().isoformat()
        if pd.Timestamp(event_date) <= pd.Timestamp.today().normalize():
            raise ValueError(
                f"{event['event_name']} is dated {event_date}, which is not a future date. "
                "Use the past-event return report for historical observations."
            )
        affected = str(event.get("affected_ticker", "") or "").strip().upper().removesuffix(".NS")
        if affected and affected.casefold() != "nan":
            if affected not in model_assets:
                raise ValueError(f"Affected ticker {affected} is not in the Nifty 50 model universe.")
            assets = [affected]
        else:
            assets = restricted or model_assets
        normalized.append((event_date, str(event["event_name"]), str(event["category"]), assets))
        symbols_needed.update(INDEX_SYMBOL if asset == INDEX_ASSET else f"{asset}.NS" for asset in assets)

    prices, download_report = load_prices(
        sorted(symbols_needed), config, logger,
        refresh=not args.use_cache, cache_only=args.use_cache,
    )
    if INDEX_SYMBOL not in prices or prices[INDEX_SYMBOL].empty:
        raise RuntimeError("Nifty 50 index prices are missing; no future event forecast was made.")
    failed = set(download_report.loc[download_report["Status"].eq("failed"), "Ticker"])
    rows = []
    failures = []
    for event_date, event_name, category, assets in normalized:
        available = [
            asset for asset in assets
            if (INDEX_SYMBOL if asset == INDEX_ASSET else f"{asset}.NS") in prices
        ]
        for asset in set(assets) - set(available):
            failures.append({
                "Event_Date": event_date, "Event_Name": event_name,
                "Instrument": asset, "Reason": "No actual price history in cache/provider.",
            })
        if not available:
            logger.warning("Skipped %s because none of its selected instruments has prices.", event_name)
            continue
        forecast = predict_event(
            event_date, event_name, category, available,
            config=config, prices=prices, model=model, bundle=bundle,
            device=device, refresh=False,
        )
        forecast["GPU"] = torch_gpu_name(device)
        rows.append(forecast)
        logger.info(
            "Forecasted %s (%s) for %d instruments on %s.",
            event_name, event_date, len(forecast), torch_gpu_name(device),
        )
    if not rows:
        raise RuntimeError("No future event produced any forecast; check the input event file and price report.")
    output = pd.concat(rows, ignore_index=True)
    output_path = args.output if args.output.is_absolute() else (Path(__file__).resolve().parent / args.output)
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    if failures:
        pd.DataFrame(failures).to_csv(ARTIFACTS_DIR / "future_event_prediction_failures.csv", index=False)
    print(output.to_string(index=False))
    print(f"\nSaved: {output_path}")
    print(
        "\nEstimates use observed historical stock responses to event categories. "
        "The event list is a scenario input; returns and risk bands are uncertain."
    )
    return 0


def torch_gpu_name(device) -> str:
    import torch
    return torch.cuda.get_device_name(device)


if __name__ == "__main__":
    raise SystemExit(main())
