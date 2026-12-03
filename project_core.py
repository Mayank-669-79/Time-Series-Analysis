"""Shared data, model, and GPU utilities for the Nifty 500 project.

Price-derived event labels indicate unusual forward price movement. They do
not identify earnings, policy, or other real-world news events.
"""
from __future__ import annotations

import json
import logging
import math
import random
import re
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import requests
import torch
from sklearn.metrics import average_precision_score, mean_absolute_error, precision_recall_curve
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
ARTIFACTS_DIR = ROOT / "artifacts"
LOG_DIR = ROOT / "logs"
PANEL_PATH = DATA_DIR / "featured_panel.parquet"
CONSTITUENTS_PATH = ROOT / "nifty500_constituents.csv"
CONSTITUENTS_URL = "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv"
PRICE_COLUMNS = ["Date", "Ticker", "Open", "High", "Low", "Close", "Volume"]
FEATURE_COLUMNS = [
    "Return_1D", "Log_Return", "High_Low_Range", "SMA_Ratio_20",
    "Volatility_20D", "RSI_14", "Volume_Ratio_20", "BB_Width_Ratio",
    "BB_Position",
]
TARGET_COLUMNS = ["Target_Return", "Target_Event", "Target_Date"]


class NumericalInstabilityError(RuntimeError):
    """A trial produced a non-finite value and can safely be marked failed."""


def amp_settings(device: torch.device, enabled: bool) -> tuple[bool, torch.dtype, bool]:
    """Choose BF16 on supported CUDA GPUs; use scaled FP16 only as a fallback."""
    use_amp = bool(enabled and device.type == "cuda")
    if not use_amp:
        return False, torch.float32, False
    if torch.cuda.is_bf16_supported():
        # Ampere RTX 30-series cards support BF16; it has FP32-like exponent
        # range and avoids the overflow/underflow that can destabilize FP16.
        return True, torch.bfloat16, False
    return True, torch.float16, True


def load_config() -> dict[str, Any]:
    legacy_path = ROOT / "config_nifty500_legacy.json"
    path = legacy_path if legacy_path.exists() else ROOT / "config.json"
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def ensure_directories() -> None:
    for path in (DATA_DIR, CACHE_DIR / "prices", ARTIFACTS_DIR, LOG_DIR):
        path.mkdir(parents=True, exist_ok=True)


def setup_logging(name: str) -> logging.Logger:
    ensure_directories()
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        file_handler = logging.FileHandler(LOG_DIR / f"{name}.log", encoding="utf-8")
        file_handler.setFormatter(fmt)
        console = logging.StreamHandler()
        console.setFormatter(fmt)
        logger.addHandler(file_handler)
        logger.addHandler(console)
    return logger


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def require_cuda(expected_name: str | None = "RTX 3050") -> torch.device:
    """Return CUDA only after a real device check; never silently use CPU."""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable to PyTorch. Training and tuning require the RTX 3050. "
            "Check Device Manager/NVIDIA drivers, then reinstall the CUDA-enabled "
            "PyTorch build using setup.ps1 and run: python gpu_check.py"
        )
    name = torch.cuda.get_device_name(0)
    if expected_name and expected_name.casefold() not in name.casefold():
        raise RuntimeError(
            f"PyTorch sees '{name}', but this project is configured to require "
            f"'{expected_name}'. Refusing to train on a different device."
        )
    try:
        torch.empty(1, device="cuda").add_(1)
        torch.cuda.synchronize()
    except Exception as exc:  # driver/runtime errors must be visible and actionable
        raise RuntimeError(
            f"The CUDA device '{name}' was detected but a GPU operation failed: {exc}. "
            "Update the NVIDIA driver and rerun gpu_check.py."
        ) from exc
    return torch.device("cuda:0")


def gpu_status() -> dict[str, Any]:
    available = torch.cuda.is_available()
    info: dict[str, Any] = {
        "torch_version": str(torch.__version__),
        "torch_cuda_runtime": torch.version.cuda,
        "cuda_available": available,
        "device_count": torch.cuda.device_count() if available else 0,
    }
    if available:
        props = torch.cuda.get_device_properties(0)
        info.update({
            "device_name": props.name,
            "total_memory_gb": round(props.total_memory / (1024**3), 2),
            "compute_capability": list(torch.cuda.get_device_capability(0)),
            "mixed_precision": torch.cuda.get_device_capability(0)[0] >= 7,
        })
    return info


def normalize_ticker(value: Any) -> str:
    ticker = str(value).strip().upper().replace(" ", "")
    if not ticker or ticker in {"NAN", "NONE"}:
        raise ValueError("Ticker symbol is blank.")
    return ticker if "." in ticker else f"{ticker}.NS"


def load_constituents(path: Path = CONSTITUENTS_PATH) -> list[str]:
    """Read a local constituent file or fetch the current official Nifty 500 CSV."""
    if path.exists():
        frame = pd.read_csv(path)
        source = str(path)
    else:
        try:
            response = requests.get(
                CONSTITUENTS_URL, timeout=30,
                headers={"User-Agent": "Mozilla/5.0 (compatible; local-research-project/1.0)"},
            )
            response.raise_for_status()
            frame = pd.read_csv(pd.io.common.BytesIO(response.content))
            source = CONSTITUENTS_URL
            frame.to_csv(path, index=False)
        except Exception as exc:
            raise RuntimeError(
                f"Could not download the current Nifty 500 constituent file ({exc}). "
                f"Save a CSV with a Symbol column as {path.name}, or use --tickers TCS,INFY."
            ) from exc
    symbol_col = next((c for c in frame.columns if c.strip().casefold() in {"symbol", "ticker"}), None)
    if symbol_col is None:
        raise ValueError(f"No Symbol or Ticker column found in constituent file {source}.")
    symbols = [normalize_ticker(x) for x in frame[symbol_col].dropna()]
    symbols = list(dict.fromkeys(symbols))
    if len(symbols) < 2:
        raise ValueError(f"Only {len(symbols)} tickers found in {source}.")
    return symbols


def _cache_filename(ticker: str) -> str:
    safe = re.sub(r"[^A-Z0-9._-]+", "_", ticker.upper())
    return f"{safe}.csv"


def normalize_price_frame(frame: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame(columns=PRICE_COLUMNS)
    data = frame.copy()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = [str(col[-1]) for col in data.columns]
    data.columns = [str(c).strip().title() for c in data.columns]
    if "Date" not in data.columns:
        if "Datetime" in data.columns:
            data = data.rename(columns={"Datetime": "Date"})
        else:
            data = data.reset_index()
            first = data.columns[0]
            data = data.rename(columns={first: "Date"})
    data.columns = [str(c).strip().title() for c in data.columns]
    if "Date" not in data:
        data = data.rename(columns={data.columns[0]: "Date"})
    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = sorted(set(required) - set(data.columns))
    if missing:
        raise ValueError(f"Price data for {ticker} lacks columns {missing}.")
    dates = pd.to_datetime(data["Date"], errors="coerce", utc=True).dt.tz_localize(None)
    result = data[required].copy()
    result.insert(0, "Date", dates)
    result["Ticker"] = ticker
    for column in required:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    result = result.replace([np.inf, -np.inf], np.nan).dropna(subset=PRICE_COLUMNS)
    result = result[(result["Close"] > 0) & (result["Volume"] >= 0)]
    result = result.sort_values("Date").drop_duplicates(["Ticker", "Date"])
    return result[PRICE_COLUMNS].reset_index(drop=True)


def _extract_ticker_frame(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame()
    if not isinstance(raw.columns, pd.MultiIndex):
        return raw.copy()
    for level in range(raw.columns.nlevels):
        labels = set(map(str, raw.columns.get_level_values(level)))
        if ticker in labels:
            try:
                return raw.xs(ticker, axis=1, level=level, drop_level=True)
            except KeyError:
                continue
    return pd.DataFrame()


def _download_batch(tickers: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
    import yfinance as yf

    raw = yf.download(
        tickers=tickers, start=start, end=end, interval="1d", auto_adjust=True,
        group_by="ticker", threads=True, progress=False, timeout=30,
    )
    return {ticker: normalize_price_frame(_extract_ticker_frame(raw, ticker), ticker) for ticker in tickers}


def download_prices(
    tickers: Iterable[str], start: str, end: str, logger: logging.Logger,
    *, batch_size: int = 40, retries: int = 3, min_rows: int = 80,
    allow_stale_cache: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download in batches, validate rows, cache successes, then retry missing names."""
    ensure_directories()
    tickers = list(dict.fromkeys(normalize_ticker(t) for t in tickers))
    end_date = pd.Timestamp(end)
    start_date = pd.Timestamp(start)
    minimum_fresh = end_date - pd.Timedelta(days=10)
    prices: dict[str, pd.DataFrame] = {}
    cached: dict[str, pd.DataFrame] = {}
    needs_refresh: list[str] = []
    for ticker in tickers:
        csv_path = CACHE_DIR / "prices" / _cache_filename(ticker)
        meta_path = csv_path.with_suffix(".json")
        if csv_path.exists() and meta_path.exists():
            try:
                metadata = json.loads(meta_path.read_text(encoding="utf-8"))
                cached_frame = normalize_price_frame(pd.read_csv(csv_path), ticker)
                cached_frame = cached_frame.loc[
                    (cached_frame["Date"] >= start_date) & (cached_frame["Date"] < end_date)
                ].reset_index(drop=True)
                start_matches = metadata.get("start") == start
                if start_matches and len(cached_frame) >= min_rows:
                    cached[ticker] = cached_frame
                    if cached_frame["Date"].max() >= minimum_fresh:
                        prices[ticker] = cached_frame
                        continue
            except Exception as exc:
                logger.warning("Ignoring unreadable cache for %s: %s", ticker, exc)
        needs_refresh.append(ticker)

    failure_reasons: dict[str, str] = {}
    for offset in range(0, len(needs_refresh), batch_size):
        batch = needs_refresh[offset:offset + batch_size]
        pending = batch[:]
        for attempt in range(1, retries + 1):
            if not pending:
                break
            try:
                downloaded = _download_batch(pending, start, end)
            except Exception as exc:
                downloaded = {}
                for ticker in pending:
                    failure_reasons[ticker] = f"batch attempt {attempt}: {exc}"
            still_pending: list[str] = []
            for ticker in pending:
                frame = downloaded.get(ticker, pd.DataFrame())
                if len(frame) >= min_rows:
                    prices[ticker] = frame
                    failure_reasons.pop(ticker, None)
                else:
                    still_pending.append(ticker)
                    failure_reasons[ticker] = f"only {len(frame)} valid rows on batch attempt {attempt}"
            pending = still_pending
            if pending and attempt < retries:
                time.sleep(min(2 ** (attempt - 1), 4))
        # Yahoo may omit individual tickers from a large response; retry those alone.
        for ticker in pending:
            for attempt in range(1, retries + 1):
                try:
                    one = _download_batch([ticker], start, end).get(ticker, pd.DataFrame())
                    if len(one) >= min_rows:
                        prices[ticker] = one
                        failure_reasons.pop(ticker, None)
                        break
                    failure_reasons[ticker] = f"only {len(one)} valid rows on individual retry {attempt}"
                except Exception as exc:
                    failure_reasons[ticker] = f"individual retry {attempt}: {exc}"
                if attempt < retries:
                    time.sleep(min(2 ** attempt, 8))

    rows: list[dict[str, Any]] = []
    for ticker in needs_refresh:
        if ticker in prices and ticker in needs_refresh:
            if len(prices[ticker]) >= min_rows:
                csv_path = CACHE_DIR / "prices" / _cache_filename(ticker)
                prices[ticker].to_csv(csv_path, index=False)
                csv_path.with_suffix(".json").write_text(
                    json.dumps({"ticker": ticker, "start": start, "end": end,
                                "rows": len(prices[ticker]), "saved_at": datetime.now().isoformat()}),
                    encoding="utf-8",
                )
                rows.append({"Ticker": ticker, "Status": "updated", "Rows": len(prices[ticker]), "Reason": ""})
                continue
        if ticker in cached and allow_stale_cache:
            prices[ticker] = cached[ticker]
            rows.append({"Ticker": ticker, "Status": "stale_cache", "Rows": len(cached[ticker]),
                         "Reason": failure_reasons.get(ticker, "latest download failed")})
        else:
            rows.append({"Ticker": ticker, "Status": "failed", "Rows": 0,
                         "Reason": failure_reasons.get(ticker, "no valid data returned")})

    for ticker in tickers:
        if ticker in prices and ticker not in needs_refresh:
            rows.append({"Ticker": ticker, "Status": "cache_hit", "Rows": len(prices[ticker]), "Reason": ""})
        elif ticker not in prices and ticker not in needs_refresh:
            rows.append({"Ticker": ticker, "Status": "failed", "Rows": 0, "Reason": "cache unavailable"})
    report = pd.DataFrame(rows, columns=["Ticker", "Status", "Rows", "Reason"])
    report.to_csv(DATA_DIR / "download_report.csv", index=False)
    if not prices:
        raise RuntimeError(
            "No usable ticker history was downloaded or found in cache. Check the internet "
            "connection, symbols, and data/download_report.csv."
        )
    combined = pd.concat(prices.values(), ignore_index=True)
    combined = combined.sort_values(["Ticker", "Date"]).drop_duplicates(["Ticker", "Date"]).reset_index(drop=True)
    logger.info("Price history ready: %d/%d tickers, %s rows; %d failed",
                combined["Ticker"].nunique(), len(tickers), f"{len(combined):,}",
                int((report["Status"] == "failed").sum()))
    return combined, report


def build_feature_panel(prices: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    horizon = int(config["forecast_horizon"])
    event_lookback = int(config["event_lookback"])
    event_quantile = float(config["event_quantile"])
    frames: list[pd.DataFrame] = []
    for ticker, original in prices.groupby("Ticker", sort=False):
        df = original.sort_values("Date").reset_index(drop=True).copy()
        close = df["Close"].astype(float)
        volume = df["Volume"].astype(float)
        log_return = np.log(close / close.shift(1))
        df["Return_1D"] = close.pct_change()
        df["Log_Return"] = log_return
        df["High_Low_Range"] = (df["High"] - df["Low"]) / close
        sma20 = close.rolling(20, min_periods=20).mean()
        df["SMA_Ratio_20"] = close / sma20 - 1
        df["Volatility_20D"] = log_return.rolling(20, min_periods=20).std()
        delta = close.diff()
        gain = delta.clip(lower=0).rolling(14, min_periods=14).mean()
        loss = (-delta.clip(upper=0)).rolling(14, min_periods=14).mean()
        rs = gain / loss.replace(0, np.nan)
        df["RSI_14"] = (100 - 100 / (1 + rs)) / 100
        volume_mean = volume.rolling(20, min_periods=20).mean()
        df["Volume_Ratio_20"] = volume / volume_mean.replace(0, np.nan)
        bb_std = close.rolling(20, min_periods=20).std()
        bb_width = (4 * bb_std).replace(0, np.nan)
        df["BB_Width_Ratio"] = bb_width / sma20
        df["BB_Position"] = (close - (sma20 - 2 * bb_std)) / bb_width

        df["Target_Return"] = close.shift(-horizon) / close - 1
        df["Target_Date"] = df["Date"].shift(-horizon)
        past_threshold = log_return.abs().rolling(
            event_lookback, min_periods=max(30, event_lookback // 2)
        ).quantile(event_quantile)
        move_threshold = past_threshold * math.sqrt(horizon)
        valid = df["Target_Return"].notna() & move_threshold.notna()
        df["Past_Event_Threshold"] = move_threshold
        df["Target_Event"] = np.nan
        df.loc[valid, "Target_Event"] = (
            df.loc[valid, "Target_Return"].abs() >= move_threshold.loc[valid]
        ).astype(float)
        frames.append(df)
    if not frames:
        raise ValueError("The price table is empty; no features can be built.")
    panel = pd.concat(frames, ignore_index=True)
    panel = panel.replace([np.inf, -np.inf], np.nan)
    return panel.sort_values(["Ticker", "Date"]).reset_index(drop=True)


@dataclass
class SequenceData:
    features_by_ticker: list[np.ndarray]
    dates_by_ticker: list[np.ndarray]
    tickers: list[str]
    samples: pd.DataFrame
    feature_columns: list[str]
    lookback: int


def make_sequence_data(panel: pd.DataFrame, config: dict[str, Any]) -> SequenceData:
    feature_columns = list(config.get("feature_columns", FEATURE_COLUMNS))
    lookback = int(config["lookback"])
    missing = sorted(set(feature_columns + TARGET_COLUMNS) - set(panel.columns))
    if missing:
        raise ValueError(f"Feature panel is missing required columns: {missing}")
    feature_arrays: list[np.ndarray] = []
    date_arrays: list[np.ndarray] = []
    tickers: list[str] = []
    sample_frames: list[pd.DataFrame] = []
    for ticker, frame in panel.groupby("Ticker", sort=True):
        group = frame.sort_values("Date").reset_index(drop=True)
        values = group[feature_columns].to_numpy(dtype=np.float32)
        dates = pd.to_datetime(group["Date"]).to_numpy(dtype="datetime64[ns]")
        valid_targets = group["Target_Return"].notna().to_numpy() & group["Target_Event"].notna().to_numpy()
        good_rows = np.isfinite(values).all(axis=1)
        bad_count = np.r_[0, np.cumsum(~good_rows)]
        ends = np.arange(len(group))
        starts = ends - lookback + 1
        in_range = starts >= 0
        window_good = np.zeros(len(group), dtype=bool)
        window_good[in_range] = (bad_count[ends[in_range] + 1] - bad_count[starts[in_range]]) == 0
        keep = valid_targets & window_good
        idx = np.flatnonzero(keep)
        if len(idx) == 0:
            continue
        ticker_id = len(feature_arrays)
        feature_arrays.append(values)
        date_arrays.append(dates)
        tickers.append(ticker)
        sample_frames.append(pd.DataFrame({
            "Ticker": ticker,
            "ticker_id": ticker_id,
            "end_idx": idx.astype(np.int32),
            "Date": pd.to_datetime(group.loc[idx, "Date"]).to_numpy(),
            "Target_Date": pd.to_datetime(group.loc[idx, "Target_Date"]).to_numpy(),
            "Target_Return": group.loc[idx, "Target_Return"].to_numpy(dtype=np.float32),
            "Target_Event": group.loc[idx, "Target_Event"].to_numpy(dtype=np.int64),
        }))
    if not sample_frames:
        raise ValueError("No complete sequence/target pairs remain. Check price coverage and lookback.")
    samples = pd.concat(sample_frames, ignore_index=True).sort_values(["Date", "Ticker"]).reset_index(drop=True)
    samples["ticker_id"] = samples["ticker_id"].astype(np.int32)
    samples["end_idx"] = samples["end_idx"].astype(np.int32)
    samples["Target_Event"] = samples["Target_Event"].astype(np.int64)
    if samples["Target_Event"].nunique() < 2:
        raise ValueError("Only one event-label class remains; adjust the date range or event quantile.")
    return SequenceData(feature_arrays, date_arrays, tickers, samples, feature_columns, lookback)


class WindowDataset(Dataset):
    def __init__(self, scaled_features: list[np.ndarray], samples: pd.DataFrame):
        self.features = scaled_features
        self.ticker_ids = samples["ticker_id"].to_numpy(dtype=np.int32)
        self.ends = samples["end_idx"].to_numpy(dtype=np.int32)
        self.returns = samples["Target_Return"].to_numpy(dtype=np.float32)
        self.events = samples["Target_Event"].to_numpy(dtype=np.float32)
        self.lookback = int(getattr(samples, "lookback", 0))

    def set_lookback(self, lookback: int) -> None:
        self.lookback = int(lookback)

    def __len__(self) -> int:
        return len(self.ends)

    def __getitem__(self, index: int):
        ticker_id = self.ticker_ids[index]
        end = self.ends[index]
        start = end - self.lookback + 1
        window = np.ascontiguousarray(self.features[ticker_id][start:end + 1], dtype=np.float32)
        return torch.from_numpy(window), torch.tensor(self.returns[index]), torch.tensor(self.events[index])


def scaler_for_cutoff(data: SequenceData, cutoff: Any) -> StandardScaler:
    cutoff_ts = np.datetime64(pd.Timestamp(cutoff).to_datetime64())
    chunks: list[np.ndarray] = []
    for values, dates in zip(data.features_by_ticker, data.dates_by_ticker):
        mask = (dates <= cutoff_ts) & np.isfinite(values).all(axis=1)
        if mask.any():
            chunks.append(values[mask])
    if not chunks:
        raise ValueError(f"No finite feature rows available on or before scaler cutoff {cutoff}.")
    scaler = StandardScaler()
    scaler.fit(np.concatenate(chunks, axis=0))
    return scaler


def transform_features(data: SequenceData, scaler: StandardScaler) -> list[np.ndarray]:
    return [scaler.transform(values).astype(np.float32, copy=False) for values in data.features_by_ticker]


def make_loader(
    scaled_features: list[np.ndarray], samples: pd.DataFrame, lookback: int,
    batch_size: int, shuffle: bool, device: torch.device,
) -> DataLoader:
    dataset = WindowDataset(scaled_features, samples)
    dataset.set_lookback(lookback)
    return DataLoader(
        dataset, batch_size=int(batch_size), shuffle=shuffle,
        num_workers=0, pin_memory=(device.type == "cuda"), drop_last=False,
    )


class FinancialTransformer(nn.Module):
    def __init__(self, n_features: int, lookback: int, params: dict[str, Any]):
        super().__init__()
        embed_dim = int(params["embed_dim"])
        n_heads = int(params["num_heads"])
        if embed_dim % n_heads:
            raise ValueError("embed_dim must be divisible by num_heads.")
        self.input_projection = nn.Linear(n_features, embed_dim)
        self.position_embedding = nn.Parameter(torch.zeros(1, lookback, embed_dim))
        nn.init.trunc_normal_(self.position_embedding, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=n_heads,
            dim_feedforward=int(params["ff_dim"]),
            dropout=float(params["dropout"]),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=int(params["num_layers"]))
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(float(params["dropout"]))
        self.return_head = nn.Linear(embed_dim, 1)
        self.event_head = nn.Linear(embed_dim, 1)

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.input_projection(inputs) + self.position_embedding[:, :inputs.shape[1], :]
        x = self.encoder(x)
        x = self.dropout(self.norm(x[:, -1, :]))
        return self.return_head(x).squeeze(-1), self.event_head(x).squeeze(-1)


def _return_scaling(samples: pd.DataFrame) -> tuple[float, float]:
    values = samples["Target_Return"].to_numpy(dtype=np.float64)
    mean = float(np.mean(values))
    scale = float(np.std(values))
    return mean, max(scale, 1e-4)


def event_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int32)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if y_true.size == 0 or len(np.unique(y_true)) < 2:
        return 0.5
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if not len(thresholds):
        return 0.5
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(np.clip(thresholds[int(np.nanargmax(f1))], 0.05, 0.95))


def evaluate_predictions(
    samples: pd.DataFrame, return_predictions: np.ndarray,
    event_probabilities: np.ndarray, threshold: float | None = None,
    target_scale: float = 1.0,
) -> dict[str, float]:
    y_return = samples["Target_Return"].to_numpy(dtype=np.float64)
    y_event = samples["Target_Event"].to_numpy(dtype=np.int32)
    pred_return = np.asarray(return_predictions, dtype=np.float64)
    probabilities = np.asarray(event_probabilities, dtype=np.float64)
    ap = float(average_precision_score(y_event, probabilities)) if len(np.unique(y_event)) > 1 else 0.0
    threshold = event_threshold(y_event, probabilities) if threshold is None else float(threshold)
    pred_event = probabilities >= threshold
    tp = int(np.sum(pred_event & (y_event == 1)))
    fp = int(np.sum(pred_event & (y_event == 0)))
    fn = int(np.sum(~pred_event & (y_event == 1)))
    mae = float(mean_absolute_error(y_return, pred_return))
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    normalized_mae = mae / max(float(target_scale), 1e-4)
    objective = 0.70 * (1 - ap) + 0.30 * min(normalized_mae, 2.0) / 2.0
    return {
        "average_precision": ap, "mae": mae, "normalized_mae": normalized_mae,
        "event_f1": float(f1), "event_precision": float(precision),
        "event_recall": float(recall), "event_threshold": float(threshold),
        "composite_score": float(objective),
    }


def _predict_loader(
    model: FinancialTransformer, loader: DataLoader, device: torch.device,
    return_mean: float, return_scale: float, amp: bool,
) -> tuple[np.ndarray, np.ndarray]:
    amp, amp_dtype, _ = amp_settings(device, amp)
    model.eval()
    return_parts: list[np.ndarray] = []
    probability_parts: list[np.ndarray] = []
    with torch.inference_mode():
        for x, _, _ in loader:
            x = x.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp):
                pred_return, pred_event = model(x)
            return_parts.append((pred_return.float().cpu().numpy() * return_scale + return_mean))
            probability_parts.append(torch.sigmoid(pred_event.float()).cpu().numpy())
    if not return_parts:
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32)
    return np.concatenate(return_parts), np.concatenate(probability_parts)


def fit_model(
    data: SequenceData, train_samples: pd.DataFrame, val_samples: pd.DataFrame,
    scaler: StandardScaler, params: dict[str, Any], config: dict[str, Any],
    *, max_epochs: int, patience: int, logger: logging.Logger | None = None,
) -> dict[str, Any]:
    device = require_cuda(config.get("require_gpu_name", "RTX 3050"))
    if train_samples.empty or val_samples.empty:
        raise ValueError("Training and validation samples must both be non-empty.")
    if train_samples["Date"].max() >= val_samples["Date"].min():
        raise ValueError("Training anchors overlap the validation period; refusing a leaky fit.")
    if train_samples["Target_Date"].max() >= val_samples["Date"].min():
        raise ValueError("Training target dates overlap validation; increase the purge gap.")
    scaled = transform_features(data, scaler)
    batch_size = int(params["batch_size"])
    train_loader = make_loader(scaled, train_samples, data.lookback, batch_size, True, device)
    val_loader = make_loader(scaled, val_samples, data.lookback, batch_size, False, device)
    ret_mean, ret_scale = _return_scaling(train_samples)
    pos = int((train_samples["Target_Event"] == 1).sum())
    neg = int((train_samples["Target_Event"] == 0).sum())
    if pos < 1 or neg < 1:
        raise ValueError(f"Training fold has only one event class (negative={neg}, positive={pos}).")
    max_pos_weight = float(config.get("max_positive_class_weight", 12.0))
    pos_weight_value = min(max(neg / pos, 1.0), max_pos_weight)
    pos_weight = torch.tensor(pos_weight_value, dtype=torch.float32, device=device)
    amp, amp_dtype, use_grad_scaler = amp_settings(
        device, bool(config.get("mixed_precision", True))
    )
    scaler_amp = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)
    model = FinancialTransformer(len(data.feature_columns), data.lookback, params).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(params["learning_rate"]),
        weight_decay=float(params.get("weight_decay", 1e-4)),
    )
    best_score = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    best_val: dict[str, float] = {}
    stale = 0
    train_loss = float("nan")
    try:
        for epoch in range(1, int(max_epochs) + 1):
            model.train()
            losses: list[float] = []
            for x, y_return, y_event in train_loader:
                x = x.to(device, non_blocking=True)
                y_return = ((y_return.to(device, non_blocking=True) - ret_mean) / ret_scale).float()
                y_event = y_event.to(device, non_blocking=True).float()
                if not (torch.isfinite(x).all() and torch.isfinite(y_return).all() and
                        torch.isfinite(y_event).all()):
                    raise ValueError(
                        "A training batch contains non-finite inputs or targets. "
                        "Check the cached price rows and feature panel."
                    )
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, dtype=amp_dtype, enabled=amp):
                    pred_return, pred_event = model(x)
                    return_loss = nn.functional.smooth_l1_loss(pred_return.float(), y_return)
                    event_loss = nn.functional.binary_cross_entropy_with_logits(
                        pred_event.float(), y_event, pos_weight=pos_weight,
                    )
                    loss = 0.5 * return_loss + 0.5 * event_loss
                if not torch.isfinite(loss):
                    if logger:
                        logger.error(
                            "Non-finite loss (amp=%s dtype=%s lr=%g batch_size=%d); "
                            "return_head_finite=%s event_head_finite=%s",
                            amp, str(amp_dtype).removeprefix("torch."),
                            float(params["learning_rate"]), batch_size,
                            bool(torch.isfinite(pred_return).all()),
                            bool(torch.isfinite(pred_event).all()),
                        )
                    raise NumericalInstabilityError(
                        "Non-finite loss during CUDA training; this hyperparameter trial "
                        "was marked failed so TPE can continue."
                    )
                scaler_amp.scale(loss).backward()
                scaler_amp.unscale_(optimizer)
                grad_norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                if not torch.isfinite(grad_norm):
                    raise NumericalInstabilityError(
                        "Non-finite gradient norm during CUDA training; this hyperparameter "
                        "trial was marked failed so TPE can continue."
                    )
                scaler_amp.step(optimizer)
                scaler_amp.update()
                losses.append(float(loss.detach().float().cpu()))
            train_loss = float(np.mean(losses)) if losses else float("nan")
            val_returns, val_probs = _predict_loader(model, val_loader, device, ret_mean, ret_scale, amp)
            metrics = evaluate_predictions(
                val_samples, val_returns, val_probs, target_scale=ret_scale,
            )
            score = metrics["composite_score"]
            if logger:
                logger.info(
                    "epoch=%d train_loss=%.5f val_AP=%.4f val_MAE=%.5f val_F1=%.4f score=%.5f precision=%s",
                    epoch, train_loss, metrics["average_precision"], metrics["mae"],
                    metrics["event_f1"], score,
                    str(amp_dtype).removeprefix("torch.") if amp else "float32",
                )
            if score < best_score - 1e-5:
                best_score = score
                best_epoch = epoch
                best_val = metrics
                best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= max(1, patience):
                    break
        if best_state is None:
            raise RuntimeError("Training ended without a valid checkpoint.")
        model.load_state_dict(best_state)
        val_returns, val_probs = _predict_loader(model, val_loader, device, ret_mean, ret_scale, amp)
        final_val_metrics = evaluate_predictions(val_samples, val_returns, val_probs, target_scale=ret_scale)
        final_val_metrics["best_epoch"] = float(best_epoch)
        final_val_metrics["train_loss"] = float(train_loss)
        final_val_metrics["class_positive_weight"] = float(pos_weight_value)
        final_val_metrics["mixed_precision"] = float(amp)
        final_val_metrics["amp_dtype"] = (
            str(amp_dtype).removeprefix("torch.") if amp else "float32"
        )
        return {
            "model": model, "best_state": best_state, "best_epoch": best_epoch,
            "val_metrics": final_val_metrics, "val_returns": val_returns,
            "val_probabilities": val_probs, "return_mean": ret_mean,
            "return_scale": ret_scale, "amp": amp,
            "amp_dtype": str(amp_dtype).removeprefix("torch.") if amp else "float32",
        }
    except torch.cuda.OutOfMemoryError as exc:
        torch.cuda.empty_cache()
        raise RuntimeError(
            f"CUDA ran out of memory with batch_size={batch_size}. Lower batch_size in "
            "config.json (try 16), close other GPU applications, or choose a smaller "
            "Transformer search space. No CPU fallback was attempted."
        ) from exc
    finally:
        del train_loader, val_loader
        if device.type == "cuda":
            torch.cuda.empty_cache()


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    temp.replace(path)


def save_bundle(
    path: Path, model: FinancialTransformer, params: dict[str, Any],
    scaler: StandardScaler, return_mean: float, return_scale: float,
    threshold: float, config: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    device = require_cuda(config.get("require_gpu_name", "RTX 3050"))
    payload = {
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "model_params": params,
        "feature_columns": list(config.get("feature_columns", FEATURE_COLUMNS)),
        "feature_mean": scaler.mean_.astype(float).tolist(),
        "feature_scale": scaler.scale_.astype(float).tolist(),
        "return_mean": float(return_mean),
        "return_scale": float(return_scale),
        "event_threshold": float(threshold),
        "forecast_horizon": int(config["forecast_horizon"]),
        "lookback": int(config["lookback"]),
        "device_name": torch.cuda.get_device_name(device),
        "torch_version": str(torch.__version__),
        "saved_at": datetime.now().isoformat(timespec="seconds"),
    }
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def load_bundle(path: Path, config: dict[str, Any]) -> tuple[FinancialTransformer, dict[str, Any], torch.device]:
    device = require_cuda(config.get("require_gpu_name", "RTX 3050"))
    if not path.exists():
        raise FileNotFoundError(f"Model bundle not found: {path}. Run 02_train_transformer.py first.")
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    model = FinancialTransformer(
        len(bundle["feature_columns"]), int(bundle["lookback"]), bundle["model_params"],
    )
    model.load_state_dict(bundle["state_dict"])
    model.to(device).eval()
    return model, bundle, device


def predict_latest(
    model: FinancialTransformer, bundle: dict[str, Any],
    feature_frame: pd.DataFrame, device: torch.device,
) -> dict[str, float]:
    features = list(bundle["feature_columns"])
    lookback = int(bundle["lookback"])
    data = feature_frame.sort_values("Date").dropna(subset=features).tail(lookback)
    if len(data) < lookback:
        raise ValueError(f"Need {lookback} recent finite feature rows; found {len(data)}.")
    raw = data[features].to_numpy(dtype=np.float32)
    means = np.asarray(bundle["feature_mean"], dtype=np.float32)
    scales = np.asarray(bundle["feature_scale"], dtype=np.float32)
    x = torch.from_numpy(((raw - means) / np.maximum(scales, 1e-8))[None, ...]).to(device)
    amp, amp_dtype, _ = amp_settings(device, True)
    with torch.inference_mode(), torch.autocast(device.type, dtype=amp_dtype, enabled=amp):
        pred_return, pred_event = model(x)
    expected_return = float(pred_return.float().cpu().item() * bundle["return_scale"] + bundle["return_mean"])
    probability = float(torch.sigmoid(pred_event.float()).cpu().item())
    horizon = int(bundle["forecast_horizon"])
    latest_date = pd.Timestamp(data["Date"].iloc[-1])
    estimated_date = (latest_date + pd.offsets.BDay(horizon)).normalize()
    return {
        "as_of_date": latest_date.date().isoformat(),
        "estimated_horizon_end": estimated_date.date().isoformat(),
        "predicted_return": expected_return,
        "event_probability": probability,
        "event_threshold": float(bundle["event_threshold"]),
        "predicted_event": int(probability >= float(bundle["event_threshold"])),
    }


def make_synthetic_prices(tickers: int = 8, days: int = 240, seed: int = 123) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=days)
    frames: list[pd.DataFrame] = []
    for i in range(tickers):
        daily = rng.normal(0.0002, 0.018 + i * 0.0003, size=days)
        shock_points = rng.choice(np.arange(25, days - 2), size=max(3, days // 30), replace=False)
        daily[shock_points] += rng.choice([-1, 1], size=len(shock_points)) * rng.uniform(0.06, 0.13, size=len(shock_points))
        close = (100 + i * 12) * np.exp(np.cumsum(daily))
        spread = rng.uniform(0.002, 0.02, size=days)
        frame = pd.DataFrame({
            "Date": dates, "Ticker": f"SYN{i:03d}.NS", "Close": close,
            "Open": close * (1 + rng.normal(0, 0.003, size=days)),
            "High": close * (1 + spread), "Low": close * (1 - spread),
            "Volume": rng.integers(100_000, 2_000_000, size=days),
        })
        frame["High"] = frame[["Open", "High", "Close"]].max(axis=1)
        frame["Low"] = frame[["Open", "Low", "Close"]].min(axis=1)
        frames.append(frame[PRICE_COLUMNS])
    return pd.concat(frames, ignore_index=True)
