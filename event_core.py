from __future__ import annotations

import json
import logging
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch import nn


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
EVENT_DIR = DATA_DIR / "events"
EVENT_INPUT = EVENT_DIR / "nifty50_major_events.csv"
FUTURE_EVENTS_PATH = EVENT_DIR / "future_events.csv"
CONSTITUENTS_PATH = ROOT / "nifty50_constituents_current.csv"
PRICE_CACHE = EVENT_DIR / "price_cache"
LEGACY_PRICE_CACHE = DATA_DIR / "cache" / "prices"
SAMPLE_PATH = EVENT_DIR / "event_stock_samples.npz"
SAMPLE_CSV_PATH = EVENT_DIR / "event_stock_samples.csv"
OBSERVATIONS_PATH = EVENT_DIR / "realized_event_returns.csv"
ARTIFACTS_DIR = ROOT / "artifacts" / "event_model"
MODEL_V3_PATH = ARTIFACTS_DIR / "nifty50_event_transformer_v3.pt"
LOG_DIR = ROOT / "logs"
CONFIG_PATH = ROOT / "config.json"
INDEX_SYMBOL = "^NSEI"
INDEX_ASSET = "NIFTY50"
FEATURE_COLUMNS = (
    "asset_return", "asset_log_return", "high_low_range",
    "volatility_5", "volatility_20", "relative_return", "volume_zscore_20",
)
EVENT_CONTEXT_COLUMNS = (
    "ctx_budget_tax", "ctx_monetary_policy", "ctx_election", "ctx_earnings",
    "ctx_regulation", "ctx_geopolitics", "ctx_global_trade", "ctx_health_disaster",
    "ctx_market_stress", "ctx_court_legal", "ctx_merger_corporate_action",
    "ctx_financial_stress", "ctx_infrastructure_energy", "ctx_company_specific",
)
MODEL_FEATURE_COLUMNS = FEATURE_COLUMNS + EVENT_CONTEXT_COLUMNS
CATEGORY_GROUPS = (
    "budget_fiscal", "corporate_earnings", "monetary_policy",
    "regulation_market_structure", "geopolitics", "global_macro_trade",
    "domestic_politics_policy", "market_stress_milestone", "other",
)
TARGET_HORIZON = 5
OBSERVATION_HORIZONS = (1, 5, 20)


def ensure_directories() -> None:
    for path in (EVENT_DIR, PRICE_CACHE, ARTIFACTS_DIR, LOG_DIR):
        path.mkdir(parents=True, exist_ok=True)


def setup_logging(name: str = "nifty50_events") -> logging.Logger:
    ensure_directories()
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(LOG_DIR / f"{name}.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    logger.propagate = False
    return logger


def load_config() -> dict[str, Any]:
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Event configuration not found: {CONFIG_PATH}")
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def require_gpu(config: dict[str, Any] | None = None) -> torch.device:
    config = config or load_config()
    expected = str(config.get("require_gpu_name", "RTX 3050")).casefold()
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available in this Python environment. Activate the project's "
            ".venv, install the CUDA-enabled PyTorch wheel from setup.ps1, and confirm "
            "the NVIDIA driver with nvidia-smi. This event pipeline will not silently "
            "fall back to CPU."
        )
    name = torch.cuda.get_device_name(0)
    if expected and expected not in name.casefold():
        raise RuntimeError(
            f"CUDA sees '{name}', but this project is configured to require '{expected}'. "
            "No model run was started. Check the laptop's NVIDIA driver and GPU selection."
        )
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    props = torch.cuda.get_device_properties(0)
    if props.total_memory < 4 * 1024**3:
        raise RuntimeError(
            f"The selected GPU has only {props.total_memory / 1024**3:.1f} GiB VRAM; "
            "at least 4 GiB is required by this configuration."
        )
    return torch.device("cuda:0")


def amp_dtype(device: torch.device) -> torch.dtype | None:
    if device.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def amp_context(device: torch.device):
    dtype = amp_dtype(device)
    if dtype is None:
        return torch.autocast(device_type="cpu", enabled=False)
    return torch.autocast(device_type="cuda", dtype=dtype, enabled=True)


def scaler_for_amp(device: torch.device):
    use_scaler = device.type == "cuda" and amp_dtype(device) == torch.float16
    return torch.amp.GradScaler("cuda", enabled=use_scaler)


def load_constituents() -> pd.DataFrame:
    if not CONSTITUENTS_PATH.exists():
        raise FileNotFoundError(
            f"Nifty 50 constituent list missing: {CONSTITUENTS_PATH}. "
            "Restore the downloaded official file before preparing the event panel."
        )
    frame = pd.read_csv(CONSTITUENTS_PATH)
    columns = {column.strip().casefold(): column for column in frame.columns}
    if "symbol" not in columns or "company name" not in columns:
        raise ValueError("The Nifty 50 constituent file needs Company Name and Symbol columns.")
    result = frame[[columns["company name"], columns["symbol"]]].copy()
    result.columns = ["Company_Name", "Symbol"]
    result["Symbol"] = result["Symbol"].astype(str).str.strip().str.upper()
    result["Ticker"] = result["Symbol"].map(
        lambda value: value if value.endswith(".NS") else f"{value}.NS"
    )
    result = result.dropna(subset=["Company_Name", "Symbol"]).drop_duplicates("Symbol")
    if len(result) != 50 or result["Symbol"].nunique() != 50:
        raise ValueError(
            f"Expected exactly 50 unique Nifty 50 names; found {len(result)}. "
            "Update the constituent snapshot from NSE Indices."
        )
    return result.reset_index(drop=True)


def _cache_path(symbol: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", symbol)
    return PRICE_CACHE / f"{safe}.csv"


def _read_official_index_file(path: Path) -> pd.DataFrame:
    """Accept NSE Indices' Date/Open/High/Low/Close CSV export and close variants."""
    if not path.exists():
        return pd.DataFrame()
    try:
        frame = pd.read_csv(path)
        normalized = {
            re.sub(r"[^a-z]", "", str(column).casefold()): column
            for column in frame.columns
        }
        date_col = next((normalized[key] for key in normalized if key in {"date", "historicaldate"}), None)
        close_col = next((normalized[key] for key in normalized if key in {"close", "closingvalue"}), None)
        open_col = next((normalized[key] for key in normalized if key in {"open", "openingvalue"}), None)
        high_col = next((normalized[key] for key in normalized if key == "high"), None)
        low_col = next((normalized[key] for key in normalized if key == "low"), None)
        if not all((date_col, close_col)):
            raise ValueError("Need Date and Close columns.")
        frame = frame.rename(columns={
            date_col: "Date", close_col: "Close",
            **({open_col: "Open"} if open_col else {}),
            **({high_col: "High"} if high_col else {}),
            **({low_col: "Low"} if low_col else {}),
        })
        frame["Date"] = pd.to_datetime(frame["Date"], dayfirst=True, errors="coerce").dt.normalize()
        frame["Close"] = pd.to_numeric(frame["Close"], errors="coerce")
        for column in ("Open", "High", "Low"):
            if column not in frame:
                frame[column] = frame["Close"]
            frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(frame["Close"])
        frame["Volume"] = 0.0
        frame["Ticker"] = INDEX_SYMBOL
        frame = frame.dropna(subset=["Date", "Close"])
        frame = frame[(frame["Close"] > 0) & (frame["High"] >= frame["Low"])]
        return frame[["Date", "Ticker", "Open", "High", "Low", "Close", "Volume"]].drop_duplicates(
            "Date", keep="last"
        ).sort_values("Date")
    except Exception as exc:
        raise ValueError(f"Could not parse official Nifty 50 price file {path}: {exc}") from exc


def _read_price_file(path: Path, symbol: str) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        frame = pd.read_csv(path)
        columns = {column.strip().casefold(): column for column in frame.columns}
        required = {"date", "open", "high", "low", "close", "volume"}
        if not required.issubset(columns):
            return pd.DataFrame()
        frame = frame.rename(columns={columns[key]: key.title() for key in required})
        frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce").dt.tz_localize(None)
        for column in ("Open", "High", "Low", "Close", "Volume"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame = frame.dropna(subset=["Date", "Open", "High", "Low", "Close"])
        frame = frame[(frame["Close"] > 0) & (frame["High"] >= frame["Low"])]
        frame["Ticker"] = symbol
        return frame[["Date", "Ticker", "Open", "High", "Low", "Close", "Volume"]].drop_duplicates(
            "Date", keep="last"
        ).sort_values("Date")
    except Exception:
        return pd.DataFrame()


def _standardize_yfinance(raw: pd.DataFrame, symbol: str) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame()
    frame = raw.copy()
    if isinstance(frame.columns, pd.MultiIndex):
        required = {"Open", "High", "Low", "Close"}
        selected_level = None
        for level in range(frame.columns.nlevels):
            values = {str(value) for value in frame.columns.get_level_values(level)}
            if required.issubset(values):
                selected_level = level
                break
        if selected_level is None:
            return pd.DataFrame()
        frame.columns = frame.columns.get_level_values(selected_level)
    frame = frame.rename_axis("Date").reset_index()
    frame.columns = [str(column).title() for column in frame.columns]
    required = {"Date", "Open", "High", "Low", "Close"}
    if not required.issubset(frame.columns):
        return pd.DataFrame()
    if "Volume" not in frame:
        frame["Volume"] = 0.0
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce").dt.tz_localize(None)
    for column in ("Open", "High", "Low", "Close", "Volume"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["Date", "Open", "High", "Low", "Close"])
    frame = frame[(frame["Close"] > 0) & (frame["High"] >= frame["Low"])]
    frame["Ticker"] = symbol
    return frame[["Date", "Ticker", "Open", "High", "Low", "Close", "Volume"]].drop_duplicates(
        "Date", keep="last"
    ).sort_values("Date")


def _fetch_one(symbol: str, start: str, end: str, tries: int, logger: logging.Logger) -> pd.DataFrame:
    import yfinance as yf

    for attempt in range(1, tries + 1):
        try:
            raw = yf.download(
                symbol, start=start, end=end, auto_adjust=True, progress=False,
                threads=False, timeout=25,
            )
            frame = _standardize_yfinance(raw, symbol)
            if not frame.empty:
                return frame
            logger.warning("No price rows returned for %s (attempt %d/%d).", symbol, attempt, tries)
        except Exception as exc:
            logger.warning(
                "Price fetch failed for %s (attempt %d/%d): %s",
                symbol, attempt, tries, str(exc).splitlines()[0][:220],
            )
        if attempt < tries:
            time.sleep(min(attempt * 2, 6))
    return pd.DataFrame()


def load_prices(
    symbols: list[str],
    config: dict[str, Any],
    logger: logging.Logger,
    refresh: bool = False,
    cache_only: bool = False,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Load cached history and backfill it from Yahoo when needed; preserve every cache."""
    ensure_directories()
    symbols = list(dict.fromkeys(symbols))
    start = str(config.get("history_start", "1995-11-03"))
    end = (pd.Timestamp.today().normalize() + pd.Timedelta(days=1)).date().isoformat()
    tries = max(1, int(config.get("download_retries", 3)))
    workers = max(1, min(6, int(config.get("download_workers", 4))))
    existing: dict[str, pd.DataFrame] = {}
    to_fetch: list[str] = []
    cutoff_recent = pd.Timestamp.today().normalize() - pd.Timedelta(days=10)
    for symbol in symbols:
        paths = [_cache_path(symbol)]
        if symbol != INDEX_SYMBOL:
            paths.append(LEGACY_PRICE_CACHE / f"{symbol}.csv")
        pieces = [_read_price_file(path, symbol) for path in paths]
        if symbol == INDEX_SYMBOL:
            official_path = ROOT / str(config.get(
                "official_index_prices_file", "data/events/official_nifty50_history.csv"
            ))
            official = _read_official_index_file(official_path)
            if not official.empty:
                pieces.append(official)
        prior = pd.concat([piece for piece in pieces if not piece.empty], ignore_index=True) if any(
            not piece.empty for piece in pieces
        ) else pd.DataFrame()
        if not prior.empty:
            prior = prior.drop_duplicates("Date", keep="last").sort_values("Date")
            existing[symbol] = prior
        complete_start = not prior.empty and prior["Date"].min() <= pd.Timestamp(start)
        current_enough = not prior.empty and prior["Date"].max() >= cutoff_recent
        if refresh or (not cache_only and not (complete_start and current_enough)):
            to_fetch.append(symbol)

    fetched: dict[str, pd.DataFrame] = {}
    if to_fetch:
        logger.info(
            "Fetching/backfilling prices for %d/%d instruments from %s; "
            "cached data remain available if a provider request fails.",
            len(to_fetch), len(symbols), start,
        )
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(_fetch_one, symbol, start, end, tries, logger): symbol
                for symbol in to_fetch
            }
            for future in as_completed(futures):
                symbol = futures[future]
                try:
                    frame = future.result()
                except Exception as exc:
                    logger.warning("Price worker failed for %s: %s", symbol, exc)
                    frame = pd.DataFrame()
                if not frame.empty:
                    fetched[symbol] = frame

    result: dict[str, pd.DataFrame] = {}
    report = []
    for symbol in symbols:
        old = existing.get(symbol, pd.DataFrame())
        new = fetched.get(symbol, pd.DataFrame())
        pieces = [piece for piece in (old, new) if not piece.empty]
        merged = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()
        if not merged.empty:
            merged = merged.drop_duplicates("Date", keep="last").sort_values("Date").reset_index(drop=True)
            merged.to_csv(_cache_path(symbol), index=False)
            result[symbol] = merged
            status = "downloaded_and_cached" if not new.empty else "cached_fallback"
            report.append({
                "Ticker": symbol, "Status": status, "Rows": len(merged),
                "First_Date": merged["Date"].min().date().isoformat(),
                "Last_Date": merged["Date"].max().date().isoformat(),
                "Note": "" if not new.empty else "Could not refresh/backfill; using local cache.",
            })
        else:
            report.append({
                "Ticker": symbol, "Status": "failed", "Rows": 0,
                "First_Date": "", "Last_Date": "", "Note": "No valid price history available.",
            })
    report_frame = pd.DataFrame(report)
    report_frame.to_csv(EVENT_DIR / "price_download_report.csv", index=False)
    return result, report_frame


def load_events(path: Path = EVENT_INPUT) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Event CSV not found: {path}. Place the supplied CSV at that path."
        )
    frame = pd.read_csv(path)
    columns = {column.strip().casefold(): column for column in frame.columns}
    required = {"event_date", "event_name", "category"}
    missing = required - set(columns)
    if missing:
        raise ValueError(f"Event CSV is missing required columns: {sorted(missing)}")
    rename = {
        columns["event_date"]: "event_date",
        columns["event_name"]: "event_name",
        columns["category"]: "category",
    }
    if "data_status" in columns:
        rename[columns["data_status"]] = "data_status"
    if "expected_nifty_direction" in columns:
        rename[columns["expected_nifty_direction"]] = "provided_direction"
    if "synthetic_impact_score_1_to_5" in columns:
        rename[columns["synthetic_impact_score_1_to_5"]] = "provided_impact_score"
    frame = frame.rename(columns=rename)
    frame["event_date"] = pd.to_datetime(frame["event_date"], errors="coerce").dt.normalize()
    frame["event_name"] = frame["event_name"].fillna("").astype(str).str.strip()
    frame["category"] = frame["category"].fillna("Other").astype(str).str.strip()
    if "data_status" not in frame:
        frame["data_status"] = "unspecified"
    else:
        frame["data_status"] = frame["data_status"].fillna("unspecified").astype(str)
    frame = frame.dropna(subset=["event_date"])
    frame = frame[frame["event_name"] != ""].copy()
    frame = frame.sort_values(["event_date", "event_name"]).reset_index(drop=True)
    if frame.empty:
        raise ValueError("The event CSV contains no valid dated event rows.")
    # These supplied labels are for audit comparisons only. They are never model targets.
    return frame


def category_group(category: str, event_name: str = "") -> str:
    text = f"{category} {event_name}".casefold()
    rules = (
        ("budget_fiscal", ("budget", "fiscal", "capital gains", "stt", "taxation", "tax hike")),
        ("corporate_earnings", ("earnings", "quarterly results", "annual results", "q1 ", "q2 ", "q3 ", "q4 ")),
        ("monetary_policy", ("rbi", "repo rate", "monetary policy", "interest rate", "rate cut", "rate hike", "mpc")),
        ("regulation_market_structure", ("sebi", "regulation", "regulatory", "market structure", "settlement", "derivatives framework")),
        ("geopolitics", ("geopolit", "war", "conflict", "strike", "sanction", "terror", "nuclear", "border")),
        ("global_macro_trade", ("global", "trade", "tariff", "crisis", "pandemic", "covid", "commodity", "currency", "liquidity", "financial shock")),
        ("domestic_politics_policy", ("election", "politic", "government", "policy", "reform", "legislation", "liberalisation", "liberalization")),
        ("market_stress_milestone", ("market stress", "record high", "record low", "crosses", "reaches", "peak", "trough", "foreign investor", "selling")),
    )
    for group, words in rules:
        if any(word in text for word in words):
            return group
    return "other"


def _company_match(event_name: str, constituents: pd.DataFrame) -> str | None:
    text = event_name.casefold()
    aliases = {
        "TCS": ("tcs", "tata consultancy services"),
        "INFY": ("infosys",),
        "RELIANCE": ("reliance industries", "reliance"),
        "HDFCBANK": ("hdfc bank",),
        "ICICIBANK": ("icici bank",),
        "SBIN": ("state bank of india", "sbi"),
        "BHARTIARTL": ("bharti airtel", "airtel"),
        "LT": ("larsen & toubro", "l&t"),
        "AXISBANK": ("axis bank",),
        "KOTAKBANK": ("kotak mahindra bank", "kotak bank"),
        "BAJFINANCE": ("bajaj finance",),
    }
    for _, row in constituents.iterrows():
        symbol = str(row["Symbol"])
        candidates = aliases.get(symbol, ())
        if not candidates:
            name = re.sub(r"\b(limited|ltd\.?|company|co\.?)\b", "", str(row["Company_Name"]), flags=re.I)
            candidates = (name.strip().casefold(),)
        if any(candidate and candidate in text for candidate in candidates):
            return symbol
    # Explicit NSE symbols such as TCS/INFY in an event title are also accepted.
    for symbol in constituents["Symbol"].tolist():
        if re.search(rf"(?<![A-Z0-9]){re.escape(symbol)}(?![A-Z0-9])", event_name.upper()):
            return symbol
    return None


def event_asset_symbols(event: pd.Series, constituents: pd.DataFrame) -> tuple[list[str], str]:
    group = category_group(str(event["category"]), str(event["event_name"]))
    if group == "corporate_earnings":
        symbol = _company_match(str(event["event_name"]), constituents)
        if symbol is None:
            return [], "corporate event has no matched Nifty 50 issuer"
        # Keep a same-date Nifty observation so a stock's excess return can be
        # separated from the broad market move, including around company events.
        return [INDEX_SYMBOL, f"{symbol}.NS"], ""
    return [INDEX_SYMBOL] + constituents["Ticker"].tolist(), ""


def _align_bars(price: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    clean = price.copy()
    clean["Date"] = pd.to_datetime(clean["Date"]).dt.normalize()
    clean = clean.drop_duplicates("Date", keep="last").set_index("Date").sort_index()
    columns = ["Open", "High", "Low", "Close", "Volume"]
    aligned = clean.reindex(calendar, method="ffill")
    for column in columns:
        if column not in aligned:
            aligned[column] = np.nan
    return aligned[columns].astype(float)


def _asset_feature_frame(bars: pd.DataFrame, index_return: pd.Series) -> pd.DataFrame:
    close = bars["Close"]
    daily_return = close.pct_change()
    log_return = np.log(close / close.shift(1))
    range_pct = (bars["High"] - bars["Low"]) / close.replace(0, np.nan)
    vol5 = daily_return.rolling(5, min_periods=5).std()
    vol20 = daily_return.rolling(20, min_periods=20).std()
    relative = daily_return - index_return
    log_volume = np.log1p(bars["Volume"].clip(lower=0))
    volume_std = log_volume.rolling(20, min_periods=20).std().replace(0, np.nan)
    volume_z = (log_volume - log_volume.rolling(20, min_periods=20).mean()) / volume_std
    # Index history exports may not include volume. Treat missing volume information as neutral.
    volume_z = volume_z.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    features = pd.DataFrame({
        "asset_return": daily_return,
        "asset_log_return": log_return,
        "high_low_range": range_pct,
        "volatility_5": vol5,
        "volatility_20": vol20,
        "relative_return": relative,
        "volume_zscore_20": volume_z,
    }, index=bars.index)
    # Clip only model inputs; realized return targets remain untouched.
    return features.replace([np.inf, -np.inf], np.nan).clip(-10, 10)


def event_context_vector(event_name: str, category: str, group: str, instrument: str = "") -> np.ndarray:
    """Small, auditable event-context flags built only from forecast-time text."""
    text = f"{event_name} {category}".casefold()
    rules = (
        ("ctx_budget_tax", ("budget", "fiscal", "tax", "gst", "capital gains", "stt")),
        ("ctx_monetary_policy", ("rbi", "repo", "rate", "monetary", "mpc", "interest")),
        ("ctx_election", ("election", "poll", "vote", "mandate", "coalition")),
        ("ctx_earnings", ("earnings", "results", "quarter", "dividend", "guidance")),
        ("ctx_regulation", ("sebi", "regulat", "rule", "derivative", "settlement", "compliance")),
        ("ctx_geopolitics", ("war", "conflict", "border", "sanction", "terror", "geopolit")),
        ("ctx_global_trade", ("global", "trade", "tariff", "commodity", "currency", "crisis")),
        ("ctx_health_disaster", ("pandemic", "covid", "health", "disaster", "flood", "earthquake")),
        ("ctx_market_stress", ("selloff", "sell-off", "market stress", "record high", "record low", "crash")),
        ("ctx_court_legal", ("court", "supreme", "judgment", "legal", "lawsuit", "verdict")),
        ("ctx_merger_corporate_action", ("merger", "acquisition", "split", "buyback", "stake sale")),
        ("ctx_financial_stress", ("bank", "default", "liquidity", "credit", "financial shock")),
        ("ctx_infrastructure_energy", ("infrastructure", "power", "energy", "oil", "gas", "railway")),
    )
    values = [float(any(token in text for token in tokens)) for _, tokens in rules]
    values.append(float(group == "corporate_earnings" and instrument not in ("", INDEX_ASSET)))
    return np.asarray(values, dtype=np.float32)


def add_event_context(sequence: np.ndarray, event_name: str, category: str, group: str,
                      instrument: str = "") -> np.ndarray:
    context = event_context_vector(event_name, category, group, instrument)
    repeated = np.broadcast_to(context, (sequence.shape[0], len(context)))
    return np.concatenate((sequence.astype(np.float32), repeated), axis=1)


@dataclass
class EventDataset:
    features: np.ndarray
    category_ids: np.ndarray
    asset_ids: np.ndarray
    targets: np.ndarray
    market_targets: np.ndarray
    excess_targets: np.ndarray
    event_dates: np.ndarray
    target_end_dates: np.ndarray
    event_ids: np.ndarray
    event_names: np.ndarray
    category_names: np.ndarray
    category_groups: np.ndarray
    instruments: np.ndarray
    assets: list[str]
    categories: list[str]
    observations: pd.DataFrame
    sample_frame: pd.DataFrame


def build_event_dataset(
    events: pd.DataFrame,
    prices: dict[str, pd.DataFrame],
    constituents: pd.DataFrame,
    config: dict[str, Any],
    logger: logging.Logger,
) -> EventDataset:
    if INDEX_SYMBOL not in prices or prices[INDEX_SYMBOL].empty:
        raise RuntimeError(
            "Nifty 50 index prices are unavailable. Add official Nifty 50 historical OHLC data "
            "to data/events/price_cache/^NSEI.csv or allow Yahoo Finance access, then retry."
        )
    index_bars = prices[INDEX_SYMBOL].copy()
    index_bars["Date"] = pd.to_datetime(index_bars["Date"]).dt.normalize()
    index_bars = index_bars.drop_duplicates("Date", keep="last").sort_values("Date").set_index("Date")
    calendar = pd.DatetimeIndex(index_bars.index)
    index_bars = index_bars.reindex(calendar)
    index_returns = index_bars["Close"].pct_change()
    assets = [INDEX_ASSET] + constituents["Symbol"].tolist()
    asset_symbol = {INDEX_ASSET: INDEX_SYMBOL}
    asset_symbol.update({row["Symbol"]: row["Ticker"] for _, row in constituents.iterrows()})
    frames: dict[str, pd.DataFrame] = {}
    aligned_bars: dict[str, pd.DataFrame] = {}
    for asset in assets:
        symbol = asset_symbol[asset]
        raw = prices.get(symbol)
        if raw is None or raw.empty:
            continue
        bars = _align_bars(raw, calendar)
        aligned_bars[asset] = bars
        frames[asset] = _asset_feature_frame(bars, index_returns)

    categories = list(CATEGORY_GROUPS)
    category_ids = {name: index for index, name in enumerate(categories)}
    asset_ids = {name: index for index, name in enumerate(assets)}
    lookback = int(config.get("lookback", 30))
    horizon = int(config.get("forecast_horizon", TARGET_HORIZON))
    if horizon != TARGET_HORIZON:
        raise ValueError("The event model uses a fixed five-session target; forecast_horizon must be 5.")

    observations: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for event_number, (_, event) in enumerate(events.iterrows()):
        event_date = pd.Timestamp(event["event_date"]).normalize()
        session_idx = int(calendar.searchsorted(event_date, side="left"))
        if session_idx >= len(calendar):
            skipped.append({"event_date": event_date.date().isoformat(),
                            "event_name": event["event_name"], "reason": "event is after available index history"})
            continue
        if session_idx < lookback:
            skipped.append({"event_date": event_date.date().isoformat(),
                            "event_name": event["event_name"],
                            "reason": "not enough pre-event price history for the configured lookback"})
            continue
        group = category_group(str(event["category"]), str(event["event_name"]))
        symbols, reason = event_asset_symbols(event, constituents)
        if reason:
            skipped.append({"event_date": event_date.date().isoformat(),
                            "event_name": event["event_name"], "reason": reason})
            continue
        event_id = f"{event_date.date().isoformat()}::{event_number}"
        for symbol in symbols:
            asset = INDEX_ASSET if symbol == INDEX_SYMBOL else symbol.removesuffix(".NS")
            if asset not in frames:
                continue
            bars = aligned_bars[asset]
            feature_frame = frames[asset]
            if session_idx + horizon >= len(calendar):
                continue
            seq = feature_frame.iloc[session_idx - lookback:session_idx].to_numpy(dtype=np.float32)
            if seq.shape != (lookback, len(FEATURE_COLUMNS)) or not np.isfinite(seq).all():
                continue
            close = bars["Close"].to_numpy(dtype=float)
            index_close = index_bars["Close"].to_numpy(dtype=float)
            if not np.isfinite(close[session_idx:session_idx + horizon + 1]).all() or close[session_idx] <= 0:
                continue
            if not np.isfinite(index_close[session_idx:session_idx + horizon + 1]).all() or index_close[session_idx] <= 0:
                continue
            returns = {}
            for h in OBSERVATION_HORIZONS:
                end_idx = session_idx + h
                returns[h] = (
                    float(close[end_idx] / close[session_idx] - 1.0)
                    if end_idx < len(calendar) and np.isfinite(close[end_idx]) else float("nan")
                )
            target_end = pd.Timestamp(calendar[session_idx + horizon])
            market_return = float(index_close[session_idx + horizon] / index_close[session_idx] - 1.0)
            raw_return = returns[horizon]
            excess_return = (0.0 if asset == INDEX_ASSET else raw_return - market_return)
            seq = add_event_context(
                seq, str(event["event_name"]), str(event["category"]), group, asset,
            )
            record = {
                "Event_ID": event_id,
                "Event_Date": event_date.date().isoformat(),
                "Effective_Market_Date": pd.Timestamp(calendar[session_idx]).date().isoformat(),
                "Target_End_Date": target_end.date().isoformat(),
                "Event_Name": str(event["event_name"]),
                "Category": str(event["category"]),
                "Category_Group": group,
                "Data_Status": str(event.get("data_status", "unspecified")),
                "Instrument": asset,
                "Ticker": symbol,
                "Return_1_Session_Pct": 100.0 * returns[1],
                "Return_5_Session_Pct": 100.0 * returns[5],
                "Market_Return_5_Session_Pct": 100.0 * market_return,
                "Excess_Return_5_Session_Pct": 100.0 * excess_return,
                "Return_20_Session_Pct": 100.0 * returns[20] if np.isfinite(returns[20]) else np.nan,
            }
            observations.append(record)
            samples.append({
                "features": seq,
                "category_id": category_ids[group],
                "asset_id": asset_ids[asset],
                "target": returns[horizon],
                "market_target": market_return,
                "excess_target": excess_return,
                "event_date": record["Event_Date"],
                "effective_market_date": record["Effective_Market_Date"],
                "target_end_date": record["Target_End_Date"],
                "event_id": event_id,
                "event_name": record["Event_Name"],
                "category_name": record["Category"],
                "category_group": group,
                "instrument": asset,
                "ticker": symbol,
            })
    if not samples:
        eligible = [key for key, value in prices.items() if not value.empty]
        raise RuntimeError(
            "No complete event-return samples could be built. Check the event dates, "
            "price coverage, and lookback setting. Instruments with data: " + ", ".join(eligible[:12])
        )
    raw_frame = pd.DataFrame(samples).sort_values(
        ["event_date", "instrument", "event_id"]
    ).reset_index(drop=True)
    # Keep model arrays aligned with the sorted event/sample audit table.
    sample_frame = raw_frame.drop(columns=["features"]).copy()
    features = np.stack(raw_frame["features"].to_list()).astype(np.float32)
    cat_values = raw_frame["category_id"].to_numpy(dtype=np.int64)
    asset_values = raw_frame["asset_id"].to_numpy(dtype=np.int64)
    target_values = raw_frame["target"].to_numpy(dtype=np.float32)
    market_target_values = raw_frame["market_target"].to_numpy(dtype=np.float32)
    excess_target_values = raw_frame["excess_target"].to_numpy(dtype=np.float32)
    sample_frame["Event_Date"] = sample_frame["event_date"]
    sample_frame["Effective_Market_Date"] = sample_frame["effective_market_date"]
    sample_frame["Target_End_Date"] = sample_frame["target_end_date"]
    sample_frame["Event_Name"] = sample_frame["event_name"]
    sample_frame["Category"] = sample_frame["category_name"]
    sample_frame["Category_Group"] = sample_frame["category_group"]
    sample_frame["Instrument"] = sample_frame["instrument"]
    sample_frame["Ticker"] = sample_frame["ticker"]
    sample_frame["Target_Return_Pct"] = 100.0 * target_values
    sample_frame["Market_Return_5_Session_Pct"] = 100.0 * market_target_values
    sample_frame["Excess_Return_5_Session_Pct"] = 100.0 * excess_target_values
    observation_frame = pd.DataFrame(observations)
    if skipped:
        pd.DataFrame(skipped).to_csv(EVENT_DIR / "skipped_event_rows.csv", index=False)
    logger.info(
        "Built %s event-instrument samples from %s input rows; date range %s to %s; "
        "five-session return mean %.3f%%, median %.3f%%.",
        f"{len(samples):,}", len(events),
        sample_frame["event_date"].min(), sample_frame["event_date"].max(),
        sample_frame["Target_Return_Pct"].mean(), sample_frame["Target_Return_Pct"].median(),
    )
    return EventDataset(
        features=features,
        category_ids=cat_values,
        asset_ids=asset_values,
        targets=target_values,
        market_targets=market_target_values,
        excess_targets=excess_target_values,
        event_dates=sample_frame["event_date"].to_numpy(dtype=str),
        target_end_dates=sample_frame["target_end_date"].to_numpy(dtype=str),
        event_ids=sample_frame["event_id"].to_numpy(dtype=str),
        event_names=sample_frame["event_name"].to_numpy(dtype=str),
        category_names=sample_frame["category_name"].to_numpy(dtype=str),
        category_groups=sample_frame["category_group"].to_numpy(dtype=str),
        instruments=sample_frame["instrument"].to_numpy(dtype=str),
        assets=assets,
        categories=categories,
        observations=observation_frame,
        sample_frame=sample_frame,
    )


def save_event_dataset(data: EventDataset) -> None:
    ensure_directories()
    np.savez_compressed(
        SAMPLE_PATH,
        features=data.features,
        category_ids=data.category_ids,
        asset_ids=data.asset_ids,
        targets=data.targets,
        market_targets=data.market_targets,
        excess_targets=data.excess_targets,
        event_dates=data.event_dates,
        target_end_dates=data.target_end_dates,
        event_ids=data.event_ids,
        event_names=data.event_names,
        category_names=data.category_names,
        category_groups=data.category_groups,
        instruments=data.instruments,
        assets=np.asarray(data.assets, dtype=str),
        categories=np.asarray(data.categories, dtype=str),
    )
    data.sample_frame.to_csv(SAMPLE_CSV_PATH, index=False)
    data.observations.to_csv(OBSERVATIONS_PATH, index=False)


def load_event_dataset() -> EventDataset:
    if not SAMPLE_PATH.exists():
        raise FileNotFoundError("Event samples are missing. Run 01_preprocess_tune.py first.")
    with np.load(SAMPLE_PATH, allow_pickle=False) as saved:
        arrays = {key: saved[key] for key in saved.files}
    sample_frame = pd.read_csv(SAMPLE_CSV_PATH)
    observations = pd.read_csv(OBSERVATIONS_PATH)
    return EventDataset(
        features=arrays["features"],
        category_ids=arrays["category_ids"],
        asset_ids=arrays["asset_ids"],
        targets=arrays["targets"],
        market_targets=arrays["market_targets"],
        excess_targets=arrays["excess_targets"],
        event_dates=arrays["event_dates"],
        target_end_dates=arrays["target_end_dates"],
        event_ids=arrays["event_ids"],
        event_names=arrays["event_names"],
        category_names=arrays["category_names"],
        category_groups=arrays["category_groups"],
        instruments=arrays["instruments"],
        assets=arrays["assets"].tolist(),
        categories=arrays["categories"].tolist(),
        observations=observations,
        sample_frame=sample_frame,
    )


def _chronological_split_dates(event_dates: np.ndarray, train_ratio: float) -> tuple[pd.Timestamp, list[str]]:
    dates = sorted(pd.to_datetime(pd.Series(event_dates).unique()))
    if len(dates) < 12:
        raise ValueError(
            f"Only {len(dates)} unique event dates have usable realized returns; "
            "at least 12 are required to make a chronological holdout."
        )
    split_index = int(math.floor(len(dates) * train_ratio))
    split_index = min(max(split_index, 3), len(dates) - 2)
    return pd.Timestamp(dates[split_index]), [pd.Timestamp(value).date().isoformat() for value in dates]


def outer_split(data: EventDataset, train_ratio: float) -> tuple[np.ndarray, np.ndarray, pd.Timestamp, list[str]]:
    test_start, unique_dates = _chronological_split_dates(data.event_dates, train_ratio)
    dates = pd.to_datetime(data.event_dates)
    end_dates = pd.to_datetime(data.target_end_dates)
    train_mask = (dates < test_start) & (end_dates < test_start)
    test_mask = dates >= test_start
    train_idx = np.flatnonzero(train_mask)
    test_idx = np.flatnonzero(test_mask)
    if len(train_idx) < 20 or len(test_idx) < 5:
        raise ValueError(
            f"Chronological split is too small after purging: train={len(train_idx)}, "
            f"test={len(test_idx)}. Improve actual price coverage before tuning."
        )
    return train_idx, test_idx, test_start, unique_dates


def inner_split(data: EventDataset, outer_train_idx: np.ndarray, validation_ratio: float):
    train_dates = sorted(pd.to_datetime(pd.Series(data.event_dates[outer_train_idx]).unique()))
    val_start = pd.Timestamp(train_dates[max(1, int(len(train_dates) * (1 - validation_ratio)))])
    dates = pd.to_datetime(data.event_dates)
    end_dates = pd.to_datetime(data.target_end_dates)
    train_mask = np.isin(np.arange(len(dates)), outer_train_idx) & (dates < val_start) & (end_dates < val_start)
    validation_mask = np.isin(np.arange(len(dates)), outer_train_idx) & (dates >= val_start)
    train_idx = np.flatnonzero(train_mask)
    val_idx = np.flatnonzero(validation_mask)
    if len(train_idx) < 15 or len(val_idx) < 5:
        raise ValueError(
            f"Inner chronological tuning split is too small after purging: "
            f"train={len(train_idx)}, validation={len(val_idx)}."
        )
    return train_idx, val_idx, val_start


def rolling_validation_splits(
    data: EventDataset, development_idx: np.ndarray, n_splits: int = 3,
    min_training_dates: int = 12,
) -> list[tuple[np.ndarray, np.ndarray, str, str]]:
    """Expanding-window, date-grouped validation blocks inside the development period."""
    dates = pd.to_datetime(data.event_dates)
    end_dates = pd.to_datetime(data.target_end_dates)
    dev_dates = sorted(pd.to_datetime(pd.Series(data.event_dates[development_idx]).unique()))
    if len(dev_dates) < min_training_dates + n_splits * 3:
        raise ValueError(
            f"Need at least {min_training_dates + n_splits * 3} development event dates "
            f"for {n_splits} purged validation blocks; found {len(dev_dates)}."
        )
    first_start = max(min_training_dates, int(round(len(dev_dates) * 0.45)))
    block_size = max(3, (len(dev_dates) - first_start) // n_splits)
    dev_mask = np.zeros(len(dates), dtype=bool)
    dev_mask[development_idx] = True
    result = []
    for fold in range(n_splits):
        start_pos = first_start + fold * block_size
        if start_pos >= len(dev_dates):
            break
        end_pos = len(dev_dates) if fold == n_splits - 1 else min(start_pos + block_size, len(dev_dates))
        if end_pos - start_pos < 3:
            continue
        start_date, end_date = pd.Timestamp(dev_dates[start_pos]), pd.Timestamp(dev_dates[end_pos - 1])
        train_mask = dev_mask & (dates < start_date) & (end_dates < start_date)
        val_mask = dev_mask & (dates >= start_date) & (dates <= end_date)
        train_idx, val_idx = np.flatnonzero(train_mask), np.flatnonzero(val_mask)
        if (len(set(data.event_dates[train_idx])) < min_training_dates or
                len(val_idx) < 5 or not np.any(data.instruments[val_idx] != INDEX_ASSET)):
            continue
        result.append((train_idx, val_idx, start_date.date().isoformat(), end_date.date().isoformat()))
    if len(result) < 2:
        raise ValueError("Could not make at least two valid purged expanding-window validation blocks.")
    return result


def fit_feature_scaler(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    flattened = features.reshape(-1, features.shape[-1]).astype(np.float64)
    mean = np.nanmean(flattened, axis=0).astype(np.float32)
    std = np.nanstd(flattened, axis=0).astype(np.float32)
    std[~np.isfinite(std) | (std < 1e-6)] = 1.0
    if not np.isfinite(mean).all():
        raise ValueError("Non-finite feature means remain after sample validation.")
    return mean, std


def scale_features(features: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    scaled = (features - mean.reshape(1, 1, -1)) / std.reshape(1, 1, -1)
    return np.clip(scaled, -10.0, 10.0).astype(np.float32)


class EventReturnTransformer(nn.Module):
    """Shared Transformer with market, stock-alpha, and 3-class alpha heads."""

    def __init__(
        self, feature_count: int, category_count: int, asset_count: int,
        embed_dim: int, num_heads: int, ff_dim: int, num_layers: int, dropout: float,
    ):
        super().__init__()
        if embed_dim % num_heads:
            raise ValueError("embed_dim must be divisible by num_heads.")
        self.input_projection = nn.Linear(feature_count, embed_dim)
        self.position = nn.Parameter(torch.zeros(1, 64, embed_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=ff_dim,
            dropout=dropout, batch_first=True, activation="gelu", norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        category_dim = min(8, max(4, embed_dim // 4))
        asset_dim = min(12, max(4, embed_dim // 3))
        self.category_embedding = nn.Embedding(category_count, category_dim)
        self.asset_embedding = nn.Embedding(asset_count, asset_dim)
        hidden = max(16, embed_dim // 2)
        self.shared_head = nn.Sequential(
            nn.LayerNorm(embed_dim + category_dim + asset_dim),
            nn.Linear(embed_dim + category_dim + asset_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.market_output = nn.Linear(hidden, 1)
        self.excess_output = nn.Linear(hidden, 1)
        self.direction_output = nn.Linear(hidden, 3)

    def forward(self, sequence: torch.Tensor, category_id: torch.Tensor, asset_id: torch.Tensor):
        length = sequence.shape[1]
        if length > self.position.shape[1]:
            raise ValueError(f"Lookback length {length} exceeds positional capacity.")
        hidden = self.input_projection(sequence) + self.position[:, :length]
        encoded = self.encoder(hidden)[:, -1, :]
        merged = torch.cat(
            (encoded, self.category_embedding(category_id), self.asset_embedding(asset_id)), dim=1
        )
        shared = self.shared_head(merged)
        return (
            self.market_output(shared).squeeze(-1),
            self.excess_output(shared).squeeze(-1),
            self.direction_output(shared),
        )


def create_model(data: EventDataset, params: dict[str, Any]) -> EventReturnTransformer:
    return EventReturnTransformer(
        feature_count=data.features.shape[-1],
        category_count=len(data.categories),
        asset_count=len(data.assets),
        embed_dim=int(params["embed_dim"]),
        num_heads=int(params["num_heads"]),
        ff_dim=int(params["ff_dim"]),
        num_layers=int(params["num_layers"]),
        dropout=float(params["dropout"]),
    )


def predict_outputs(
    model: nn.Module, x: np.ndarray, category_ids: np.ndarray, asset_ids: np.ndarray,
    mean: np.ndarray, std: np.ndarray, device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    scaled = scale_features(x, mean, std)
    x_tensor = torch.from_numpy(scaled).to(device)
    cat_tensor = torch.as_tensor(category_ids, dtype=torch.long, device=device)
    asset_tensor = torch.as_tensor(asset_ids, dtype=torch.long, device=device)
    with torch.no_grad(), amp_context(device):
        market_output, excess_output, class_logits = model(x_tensor, cat_tensor, asset_tensor)
    return (
        market_output.float().detach().cpu().numpy(),
        excess_output.float().detach().cpu().numpy(),
        class_logits.float().detach().cpu().numpy(),
    )


def predict_array(
    model: nn.Module, x: np.ndarray, category_ids: np.ndarray, asset_ids: np.ndarray,
    mean: np.ndarray, std: np.ndarray, device: torch.device,
) -> np.ndarray:
    """Compatibility helper returning only the continuous return estimate."""
    return predict_outputs(model, x, category_ids, asset_ids, mean, std, device)[1]


def event_date_sample_weights(event_dates: np.ndarray) -> np.ndarray:
    """Give each event date equal total training weight after ticker expansion."""
    _, inverse, counts = np.unique(np.asarray(event_dates, dtype=str), return_inverse=True, return_counts=True)
    weights = (1.0 / counts[inverse]).astype(np.float32)
    return weights / max(float(weights.mean()), 1e-12)


def neutral_band_from_training(data: EventDataset, train_idx: np.ndarray, config: dict | None = None) -> float:
    config = config or {}
    stock_mask = data.instruments[train_idx] != INDEX_ASSET
    absolute = np.abs(data.excess_targets[train_idx][stock_mask])
    absolute = absolute[np.isfinite(absolute)]
    if not len(absolute):
        return float(config.get("neutral_band_min", 0.0025))
    quantile = float(config.get("neutral_band_abs_quantile", 0.30))
    candidate = float(np.quantile(absolute, quantile))
    return float(np.clip(candidate, float(config.get("neutral_band_min", 0.0025)),
                          float(config.get("neutral_band_max", 0.01))))


def return_classes(excess_returns: np.ndarray, neutral_band: float) -> np.ndarray:
    values = np.asarray(excess_returns, dtype=np.float64).reshape(-1)
    labels = np.ones(len(values), dtype=np.int64)  # NEUTRAL
    labels[values < -neutral_band] = 0  # DOWN
    labels[values > neutral_band] = 2  # UP
    return labels


def event_class_metrics(
    class_logits: np.ndarray, excess_returns: np.ndarray, event_dates: np.ndarray,
    neutral_band: float,
) -> dict[str, float]:
    logits = np.asarray(class_logits, dtype=np.float64)
    actual = return_classes(excess_returns, neutral_band)
    predicted = logits.argmax(axis=1)
    weights = event_date_sample_weights(np.asarray(event_dates, dtype=str))
    recalls = []
    f1s = []
    for label in range(3):
        mask = actual == label
        if not mask.any():
            continue
        recalls.append(float(np.average(predicted[mask] == label, weights=weights[mask])))
        pred_mask = predicted == label
        precision = (float(np.average(actual[pred_mask] == label, weights=weights[pred_mask]))
                     if pred_mask.any() else 0.0)
        recall = recalls[-1]
        f1s.append(2 * precision * recall / max(precision + recall, 1e-12))
    correct = predicted == actual
    _, inverse, counts = np.unique(np.asarray(event_dates, dtype=str), return_inverse=True, return_counts=True)
    date_accuracy = np.bincount(inverse, weights=correct.astype(np.float64)) / counts
    probabilities = torch.softmax(torch.as_tensor(logits), dim=1).numpy()
    return {
        "direction_hit_rate": float(correct.mean()),
        "date_weighted_direction_hit_rate": float(date_accuracy.mean()),
        "balanced_direction_accuracy": float(np.mean(recalls)) if recalls else 0.0,
        "macro_f1": float(np.mean(f1s)) if f1s else 0.0,
        "down_recall": recalls[0] if len(recalls) > 0 else 0.0,
        "neutral_recall": recalls[1] if len(recalls) > 1 else 0.0,
        "up_recall": recalls[2] if len(recalls) > 2 else 0.0,
        "mean_up_score_uncalibrated": float(probabilities[:, 2].mean()),
        "neutral_band": float(neutral_band),
        "down_samples": int(np.sum(actual == 0)),
        "neutral_samples": int(np.sum(actual == 1)),
        "up_samples": int(np.sum(actual == 2)),
    }


def direction_metrics(
    class_logits: np.ndarray, actual_returns: np.ndarray, event_dates: np.ndarray,
    neutral_band: float = 0.005,
) -> dict[str, float]:
    """Compatibility name for the three-class market-relative direction metrics."""
    logits = np.asarray(class_logits)
    if logits.ndim == 1:
        # Binary legacy scores are mapped to a 3-logit surface for old callers.
        logits = np.column_stack((-logits, np.zeros_like(logits), logits))
    return event_class_metrics(logits, actual_returns, event_dates, neutral_band)


def evaluate_model(
    model: nn.Module, data: EventDataset, indices: np.ndarray,
    mean: np.ndarray, std: np.ndarray, device: torch.device,
    neutral_band: float = 0.005,
) -> tuple[dict[str, float], np.ndarray]:
    market_predictions, excess_predictions, class_logits = predict_outputs(
        model, data.features[indices], data.category_ids[indices], data.asset_ids[indices],
        mean, std, device,
    )
    actual = data.targets[indices]
    is_market = data.instruments[indices] == INDEX_ASSET
    event_ids = data.event_ids[indices]
    market_by_event = {str(event_ids[i]): float(market_predictions[i])
                       for i in np.flatnonzero(is_market)}
    raw_predictions = np.asarray([
        float(market_predictions[i]) if is_market[i] else
        market_by_event.get(str(event_ids[i]), 0.0) + float(excess_predictions[i])
        for i in range(len(indices))
    ], dtype=np.float32)
    stock = ~is_market
    if not stock.any():
        stock = np.ones(len(indices), dtype=bool)
    stock_actual = actual[stock]
    stock_predicted = raw_predictions[stock]
    excess_actual = data.excess_targets[indices][stock]
    direction = event_class_metrics(
        class_logits[stock], excess_actual, data.event_dates[indices][stock], neutral_band,
    )
    rmse = float(np.sqrt(mean_squared_error(stock_actual, stock_predicted)))
    r2 = float(r2_score(stock_actual, stock_predicted)) if len(stock_actual) > 1 else float("nan")
    market_mask = is_market
    market_mae = float(mean_absolute_error(actual[market_mask], market_predictions[market_mask])) if market_mask.any() else float("nan")
    return {
        "mae": float(mean_absolute_error(stock_actual, stock_predicted)),
        "rmse": rmse,
        "r2": r2,
        "market_return_mae": market_mae,
        "excess_return_mae": float(mean_absolute_error(excess_actual, excess_predictions[stock])),
        **direction,
        "regression_sign_hit_rate": float(np.mean((excess_predictions[stock] >= 0) == (excess_actual >= 0))),
        "samples": int(np.sum(stock)),
        "event_dates": int(len(np.unique(data.event_dates[indices]))),
    }, raw_predictions


def _masked_weighted_mean(losses: torch.Tensor, weights: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if not bool(mask.any()):
        return losses.sum() * 0.0
    selected_weights = weights[mask]
    return (losses[mask] * selected_weights).sum() / selected_weights.sum().clamp_min(1e-8)


def train_model(
    data: EventDataset,
    train_idx: np.ndarray,
    validation_idx: np.ndarray | None,
    params: dict[str, Any],
    config: dict[str, Any],
    device: torch.device,
    logger: logging.Logger,
    max_epochs: int,
    patience: int,
    log_epochs: bool = False,
):
    mean, std = fit_feature_scaler(data.features[train_idx])
    train_x = torch.from_numpy(scale_features(data.features[train_idx], mean, std)).to(device)
    train_c = torch.as_tensor(data.category_ids[train_idx], dtype=torch.long, device=device)
    train_a = torch.as_tensor(data.asset_ids[train_idx], dtype=torch.long, device=device)
    train_market_y = torch.as_tensor(data.market_targets[train_idx], dtype=torch.float32, device=device)
    train_excess_y = torch.as_tensor(data.excess_targets[train_idx], dtype=torch.float32, device=device)
    train_is_market = torch.as_tensor(data.instruments[train_idx] == INDEX_ASSET, dtype=torch.bool, device=device)
    date_weights = torch.from_numpy(event_date_sample_weights(data.event_dates[train_idx])).to(device)
    neutral_band = neutral_band_from_training(data, train_idx, config)
    train_classes = return_classes(data.excess_targets[train_idx], neutral_band)
    train_class_y = torch.as_tensor(train_classes, dtype=torch.long, device=device)
    class_counts = torch.bincount(train_class_y[~train_is_market], minlength=3).float()
    present = class_counts > 0
    class_weights = torch.ones(3, dtype=torch.float32, device=device)
    if bool(present.any()):
        class_weights[present] = class_counts[present].sum() / (present.sum() * class_counts[present])
        class_weights = class_weights / class_weights[present].mean().clamp_min(1e-8)
    if validation_idx is not None and len(validation_idx):
        val_x = torch.from_numpy(scale_features(data.features[validation_idx], mean, std)).to(device)
        val_c = torch.as_tensor(data.category_ids[validation_idx], dtype=torch.long, device=device)
        val_a = torch.as_tensor(data.asset_ids[validation_idx], dtype=torch.long, device=device)
        val_market_y = torch.as_tensor(data.market_targets[validation_idx], dtype=torch.float32, device=device)
        val_excess_y = torch.as_tensor(data.excess_targets[validation_idx], dtype=torch.float32, device=device)
        val_is_market = data.instruments[validation_idx] == INDEX_ASSET
        val_dates = data.event_dates[validation_idx]
    else:
        val_x = val_c = val_a = val_market_y = val_excess_y = val_dates = None
        val_is_market = None

    model = create_model(data, params).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(params["learning_rate"]),
        weight_decay=float(params["weight_decay"]),
    )
    huber = nn.SmoothL1Loss(beta=float(config.get("huber_beta", 0.015)), reduction="none")
    direction_ce = nn.CrossEntropyLoss(weight=class_weights, reduction="none")
    direction_weight = float(params.get("classification_loss_weight", config.get("classification_loss_weight", 0.5)))
    grad_scaler = scaler_for_amp(device)
    batch_size = min(int(params["batch_size"]), int(config.get("max_batch_size", 64)))
    best_state = None
    best_direction_score = -float("inf")
    best_validation_mae = float("inf")
    best_epoch = 0
    bad_epochs = 0
    history: list[dict[str, float]] = []
    for epoch in range(1, max_epochs + 1):
        model.train()
        permutation = torch.randperm(len(train_market_y), device=device)
        batch_losses, market_losses, excess_losses, class_losses = [], [], [], []
        for batch in permutation.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            with amp_context(device):
                market_pred, excess_pred, direction_logits = model(train_x[batch], train_c[batch], train_a[batch])
                weights = date_weights[batch]
                market_mask = train_is_market[batch]
                stock_mask = ~market_mask
                market_loss = _masked_weighted_mean(
                    huber(market_pred.float(), train_market_y[batch]), weights, market_mask,
                )
                excess_loss = _masked_weighted_mean(
                    huber(excess_pred.float(), train_excess_y[batch]), weights, stock_mask,
                )
                class_per_row = direction_ce(direction_logits.float(), train_class_y[batch])
                class_loss = _masked_weighted_mean(class_per_row, weights, stock_mask)
                loss = market_loss + excess_loss + direction_weight * class_loss
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    "Non-finite multi-task loss; inspect price gaps and event target construction."
                )
            grad_scaler.scale(loss).backward()
            grad_scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            grad_scaler.step(optimizer)
            grad_scaler.update()
            batch_losses.append(float(loss.detach().float().item()))
            market_losses.append(float(market_loss.detach().float().item()))
            excess_losses.append(float(excess_loss.detach().float().item()))
            class_losses.append(float(class_loss.detach().float().item()))
        model.eval()
        train_loss = float(np.mean(batch_losses))
        train_market = float(np.mean(market_losses))
        train_excess = float(np.mean(excess_losses))
        train_class = float(np.mean(class_losses))
        with torch.no_grad(), amp_context(device):
            if val_x is not None:
                val_market_pred, val_excess_pred, val_logits = model(val_x, val_c, val_a)
                val_market_pred = val_market_pred.float().detach().cpu().numpy()
                val_excess_pred = val_excess_pred.float().detach().cpu().numpy()
                val_logits = val_logits.float().detach().cpu().numpy()
                val_market_actual = val_market_y.detach().cpu().numpy()
                val_excess_actual = val_excess_y.detach().cpu().numpy()
                val_market_map = {
                    str(data.event_ids[validation_idx][i]): float(val_market_pred[i])
                    for i in np.flatnonzero(val_is_market)
                }
                val_raw_pred = np.asarray([
                    float(val_market_pred[i]) if val_is_market[i] else
                    val_market_map.get(str(data.event_ids[validation_idx][i]), 0.0) + float(val_excess_pred[i])
                    for i in range(len(validation_idx))
                ])
                val_stock = ~val_is_market
                val_mae = float(np.mean(np.abs(data.targets[validation_idx][val_stock] - val_raw_pred[val_stock])))
                val_direction = event_class_metrics(
                    val_logits[val_stock], val_excess_actual[val_stock], val_dates[val_stock], neutral_band,
                )
            else:
                val_mae = None
                val_direction = None
        history.append({
            "epoch": epoch, "train_loss": train_loss, "train_market_huber": train_market,
            "train_excess_huber": train_excess, "train_direction_ce": train_class,
            "validation_mae": val_mae,
            "validation_direction_hit_rate": (
                val_direction["direction_hit_rate"] if val_direction is not None else None
            ),
            "validation_date_weighted_direction_hit_rate": (
                val_direction["date_weighted_direction_hit_rate"] if val_direction is not None else None
            ),
            "validation_balanced_direction_accuracy": (
                val_direction["balanced_direction_accuracy"] if val_direction is not None else None
            ),
            "validation_macro_f1": val_direction["macro_f1"] if val_direction is not None else None,
        })
        if log_epochs:
            if val_direction is not None:
                logger.info(
                    "epoch=%d total=%.5f market_huber=%.5f excess_huber=%.5f class_ce=%.5f "
                    "val_raw_MAE=%.3f%% val_balanced_acc=%.1f%% val_macro_F1=%.1f%% neutral_band=%.2f%%",
                    epoch, train_loss, train_market, train_excess, train_class, val_mae * 100,
                    val_direction["balanced_direction_accuracy"] * 100,
                    val_direction["macro_f1"] * 100, neutral_band * 100,
                )
            else:
                logger.info(
                    "epoch=%d total=%.5f market_huber=%.5f excess_huber=%.5f direction_ce=%.5f precision=%s",
                    epoch, train_loss, train_market, train_excess, train_class,
                    str(amp_dtype(device)).replace("torch.", ""),
                )
        if val_direction is None:
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            score = val_direction["balanced_direction_accuracy"]
            improved = score > best_direction_score + 1e-9 or (
                abs(score - best_direction_score) <= 1e-9 and val_mae < best_validation_mae
            )
            if improved:
                best_direction_score = score
                best_validation_mae = val_mae
                best_epoch = epoch
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                bad_epochs = 0
            else:
                bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is None:
        raise RuntimeError("Training did not produce a valid model checkpoint.")
    model.load_state_dict(best_state)
    return {
        "model": model,
        "feature_mean": mean,
        "feature_std": std,
        "best_epoch": best_epoch,
        "best_validation_mae": best_validation_mae if np.isfinite(best_validation_mae) else None,
        "best_validation_direction_hit_rate": (
            best_direction_score if np.isfinite(best_direction_score) else None
        ),
        "neutral_band": neutral_band,
        "class_weights": class_weights.detach().cpu().numpy().tolist(),
        "history": history,
    }


def save_bundle(
    path: Path,
    model: nn.Module,
    data: EventDataset,
    params: dict[str, Any],
    feature_mean: np.ndarray,
    feature_std: np.ndarray,
    metadata: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model_version": 3,
        "direction_head": "DOWN_NEUTRAL_UP market-relative stock excess return classes",
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "params": params,
        "feature_mean": feature_mean,
        "feature_std": feature_std,
        "assets": data.assets,
        "categories": data.categories,
        "feature_columns": list(MODEL_FEATURE_COLUMNS),
        "lookback": int(data.features.shape[1]),
        "forecast_horizon": TARGET_HORIZON,
        "metadata": metadata,
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(bundle, temporary)
    temporary.replace(path)


def load_bundle(path: Path, config: dict[str, Any] | None = None):
    config = config or load_config()
    if not path.exists():
        raise FileNotFoundError(f"Trained event model not found: {path}. Run 02_train_transformer.py first.")
    device = require_gpu(config)
    bundle = torch.load(path, map_location="cpu", weights_only=False)
    if int(bundle.get("model_version", 0)) < 3:
        raise RuntimeError(
            "This checkpoint uses the old binary/raw-return target. Run "
            "01_preprocess_tune.py and 02_train_transformer.py to rebuild the v3 model."
        )
    stub = EventDataset(
        features=np.empty((1, int(bundle["lookback"]), len(bundle["feature_columns"])), np.float32),
        category_ids=np.zeros(1, np.int64), asset_ids=np.zeros(1, np.int64),
        targets=np.zeros(1, np.float32), market_targets=np.zeros(1, np.float32),
        excess_targets=np.zeros(1, np.float32), event_dates=np.array(["2000-01-01"]),
        target_end_dates=np.array(["2000-01-08"]), event_ids=np.array([""]),
        event_names=np.array([""]), category_names=np.array([""]),
        category_groups=np.array([""]), instruments=np.array([""]),
        assets=bundle["assets"], categories=bundle["categories"],
        observations=pd.DataFrame(), sample_frame=pd.DataFrame(),
    )
    model = create_model(stub, bundle["params"]).to(device)
    try:
        model.load_state_dict(bundle["state_dict"])
    except RuntimeError as exc:
        raise RuntimeError(
            "This checkpoint predates direct direction training. Run the new "
            "01_preprocess_tune.py and 02_train_transformer.py steps to rebuild it."
        ) from exc
    model.eval()
    return model, bundle, device


def build_live_sequence(
    asset: str, event_date: str, prices: dict[str, pd.DataFrame],
    bundle: dict[str, Any], config: dict[str, Any],
    event_name: str = "", category: str = "Other",
) -> np.ndarray:
    if INDEX_SYMBOL not in prices or asset not in bundle["assets"]:
        raise ValueError(f"Missing Nifty 50 index prices or unsupported asset {asset}.")
    symbol = INDEX_SYMBOL if asset == INDEX_ASSET else f"{asset}.NS"
    if symbol not in prices or prices[symbol].empty:
        raise ValueError(f"No usable daily prices are available for {asset} ({symbol}).")
    index = prices[INDEX_SYMBOL].copy()
    index["Date"] = pd.to_datetime(index["Date"]).dt.normalize()
    index = index.drop_duplicates("Date").set_index("Date").sort_index()
    calendar = pd.DatetimeIndex(index.index)
    market_pos = min(int(calendar.searchsorted(pd.Timestamp(event_date).normalize(), side="left")), len(calendar))
    # For a future date beyond the latest close, all features end at the latest observed close.
    feature_pos = min(market_pos, len(calendar))
    market_ret = index["Close"].pct_change()
    bars = _align_bars(prices[symbol], calendar)
    features = _asset_feature_frame(bars, market_ret).to_numpy(dtype=np.float32)
    lookback = int(bundle["lookback"])
    if feature_pos >= lookback:
        sequence = features[feature_pos - lookback:feature_pos]
    else:
        raise ValueError(f"Not enough pre-event history for {asset}; need {lookback} sessions.")
    group = category_group(category, event_name)
    sequence = add_event_context(sequence, event_name, category, group, asset)
    if sequence.shape[0] != lookback or not np.isfinite(sequence).all():
        raise ValueError(f"Recent price features for {asset} contain gaps; refresh the price cache.")
    return sequence


def predict_event(
    event_date: str,
    event_name: str,
    category: str,
    assets: list[str],
    config: dict[str, Any] | None = None,
    prices: dict[str, pd.DataFrame] | None = None,
    model=None,
    bundle=None,
    device=None,
    refresh: bool = False,
) -> pd.DataFrame:
    config = config or load_config()
    model_path = MODEL_V3_PATH
    if model is None or bundle is None or device is None:
        model, bundle, device = load_bundle(model_path, config)
    normalized_date = pd.Timestamp(event_date).date().isoformat()
    if pd.Timestamp(normalized_date) <= pd.Timestamp.today().normalize():
        raise ValueError("Enter an event date after today. For historical events, review realized_event_returns.csv.")
    assets = [asset for asset in dict.fromkeys(assets) if asset in bundle["assets"]]
    requested_assets = [asset for asset in assets if asset != INDEX_ASSET]
    include_index = INDEX_ASSET in assets
    if not requested_assets and not include_index:
        raise ValueError("No selected stock is present in the saved Nifty 50 model universe.")
    prediction_assets = [INDEX_ASSET] + requested_assets
    symbols = [INDEX_SYMBOL] + [f"{asset}.NS" for asset in requested_assets]
    if prices is None:
        prices, report = load_prices(symbols, config, setup_logging("nifty50_event_prediction"), refresh=refresh)
        if report["Status"].eq("failed").any():
            failed = report.loc[report["Status"].eq("failed"), "Ticker"].tolist()
            raise RuntimeError(
                "Price history could not be obtained for " + ", ".join(failed[:8]) +
                ". Check internet access or restore their cache; forecasts were not silently skipped."
            )
    group = category_group(category, event_name)
    category_id = bundle["categories"].index(group)
    sequences = np.stack([
        build_live_sequence(asset, normalized_date, prices, bundle, config, event_name, category)
        for asset in prediction_assets
    ])
    asset_ids = np.asarray([bundle["assets"].index(asset) for asset in prediction_assets])
    market_arr, excess_arr, logits_arr = predict_outputs(
        model, sequences, np.full(len(prediction_assets), category_id, dtype=np.int64), asset_ids,
        np.asarray(bundle["feature_mean"]), np.asarray(bundle["feature_std"]), device,
    )
    market_return = float(market_arr[0])
    rows = []
    output_assets = ([INDEX_ASSET] if include_index else []) + requested_assets
    asset_pos = {asset: index for index, asset in enumerate(prediction_assets)}
    for asset in output_assets:
        pos = asset_pos[asset]
        is_index = asset == INDEX_ASSET
        excess = 0.0 if is_index else float(excess_arr[pos])
        y = market_return if is_index else market_return + excess
        if is_index:
            predicted_direction = "MARKET_UP" if market_return >= 0 else "MARKET_DOWN"
            down_score = neutral_score = up_score = float("nan")
        else:
            probabilities = torch.softmax(torch.as_tensor(logits_arr[pos]), dim=0).numpy()
            predicted_direction = ("DOWN", "NEUTRAL", "UP")[int(np.argmax(probabilities))]
            down_score, neutral_score, up_score = (float(value) for value in probabilities)
        metadata = bundle.get("metadata", {})
        support = int(metadata.get("training_support", {}).get(f"{asset}|{group}", 0))
        residual_low = float(metadata.get("residual_q05", -metadata.get("validation_rmse", 0.05)))
        residual_high = float(metadata.get("residual_q95", metadata.get("validation_rmse", 0.05)))
        predicted_close = float(prices[f"{asset}.NS"]["Close"].dropna().iloc[-1]) if asset != INDEX_ASSET else float(
            prices[INDEX_SYMBOL]["Close"].dropna().iloc[-1]
        )
        rows.append({
            "Event_Date": normalized_date,
            "Event_Name": event_name,
            "Category": category,
            "Category_Group": group,
            "Ticker": INDEX_SYMBOL if asset == INDEX_ASSET else f"{asset}.NS",
            "Instrument": asset,
            "Latest_Close": (float(prices[INDEX_SYMBOL]["Close"].dropna().iloc[-1]) if is_index else
                             float(prices[f"{asset}.NS"]["Close"].dropna().iloc[-1])),
            "Expected_Return_5_Session_Percent": 100.0 * float(y),
            "Expected_Excess_Return_vs_Nifty_5_Session_Percent": 100.0 * excess,
            "Predicted_Nifty_Return_5_Session_Percent": 100.0 * market_return,
            "Predicted_Direction": predicted_direction,
            "Down_Score_Uncalibrated": down_score,
            "Neutral_Score_Uncalibrated": neutral_score,
            "Up_Score_Uncalibrated": up_score,
            "Estimated_Lower_Return_5_Session_Percent": 100.0 * float(y + residual_low),
            "Estimated_Upper_Return_5_Session_Percent": 100.0 * float(y + residual_high),
            "Training_Examples_For_This_Stock_And_Category": support,
            "Support_Flag": "low support" if support < 10 else "usable sample count",
            "Return_Horizon_Sessions": TARGET_HORIZON,
            "Neutral_Band_Percent": 100.0 * float(metadata.get("neutral_band", 0.005)),
            "Interpretation": (
                "Expected stock return combines a modeled Nifty benchmark with modeled stock excess return; "
                "relative class scores are uncalibrated."
            ),
        })
    return pd.DataFrame(rows)


def run_device_summary(device: torch.device) -> dict[str, Any]:
    props = torch.cuda.get_device_properties(device)
    return {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device),
        "vram_gib": round(props.total_memory / 1024**3, 2),
        "amp_dtype": str(amp_dtype(device)).replace("torch.", ""),
    }
