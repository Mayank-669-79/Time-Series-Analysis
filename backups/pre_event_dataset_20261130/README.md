# Nifty 500 Event Proxy and Portfolio Forecasts

This project reuses the uploaded notebook's rolling return, volatility, RSI, Bollinger-band and volume features, plus its forward five-session return idea. It replaces the TensorFlow training path with CUDA-enabled PyTorch for this Windows laptop.

## Important interpretation

The model predicts an **unusual price-movement proxy** over the next five trading sessions. Historical labels are made from adjusted OHLCV prices and a trailing volatility threshold. They do not identify actual news, earnings, policy announcements, or future event dates. The displayed horizon-end date is an estimate based on business days and does not account for exchange holidays. Predictions are research estimates, not investment advice or guaranteed returns.

## Windows setup

The laptop currently has Python 3.13 and an NVIDIA GeForce RTX 3050 with 6 GB VRAM. The project creates its own `.venv` and requires that PyTorch see the RTX 3050; it never silently switches to CPU.

1. Open this folder in VS Code.
2. In a PowerShell terminal, run:

   ```powershell
   .\setup.ps1 -OpenVSCode
   ```

   The setup installs PyTorch 2.7.1 from the CUDA 12.8 wheel index, installs the remaining compatible dependencies, and runs `gpu_check.py`. When a second drive has enough free space, it stages the large download there to reduce pressure on C:. The PyTorch wheel carries the CUDA runtime it needs; a separate CUDA Toolkit install is not required. If installation is interrupted, rerun the same command.
3. Verify GPU access later with:

   ```powershell
   & .\.venv\Scripts\python.exe .\gpu_check.py
   ```

The setup deliberately stops if CUDA is unavailable or the selected card is not identified as RTX 3050. The official TensorFlow documentation says native-Windows GPU support ended after TensorFlow 2.10; this project uses native-Windows PyTorch instead. See [TensorFlow's Windows installation notes](https://www.tensorflow.org/install/pip#windows-native) and [PyTorch's Windows install and CUDA check](https://pytorch.org/get-started/locally/).

## Four project steps

### 1. Prepare data, label price moves, and tune

```powershell
& .\.venv\Scripts\python.exe .\01_preprocess_tune.py
```

This downloads the current Nifty 500 constituent list from Nifty Indices (or reads `nifty500_constituents.csv` if you provide one), fetches adjusted daily OHLCV, validates and caches prices ticker by ticker, engineers features, builds price-derived labels, and runs 30 Optuna TPE trials over one expanding walk-forward fold by default. This reduces tuning time; the validation result for each trial is based on one chronological split. It searches Transformer width, attention heads, feed-forward width, encoder depth, dropout, learning rate, batch size and weight decay. The search bounds are based on reported Optuna/TPE Transformer configurations for stock forecasting; see [the research notes](references/research_basis.md). Learning rates are capped at 0.001, closer to the approximately 0.0001–0.0008 values reported in the stock study and below the unstable 0.0027 setting from the interrupted trial. The test period is excluded from tuning. There is no Optuna pruning, so pruning cannot end the study early. The SQLite study and best parameters survive a restart.

On the RTX 3050, mixed precision uses BF16 when the installed CUDA runtime supports it; this avoids FP16's narrow numeric range. If BF16 is unavailable, training uses scaled FP16. A non-finite model loss marks only that trial as failed and allows Optuna to continue; invalid cached feature batches still stop with a direct data error.

Categorical search values, including feed-forward width, stay fixed across trials so the SQLite study can be resumed without Optuna's dynamic categorical-space error.

The earlier runs created the panel and Optuna studies using different search or fold settings. Optuna does not allow changing categorical choices inside an existing study, and trials with different fold counts should not be mixed. So `--reuse-panel` keeps prior studies and their trial histories intact and starts or resumes a versioned `search_v3_folds1` study by default in the same SQLite database. It reads the existing panel without downloading prices or rewriting it. If `--folds` is overridden, the study and export filename include that fold count:

```powershell
& .\.venv\Scripts\python.exe .\01_preprocess_tune.py --reuse-panel
```

Older trials remain in the database. The new one-fold study continues until it has 30 completed trials (with a bounded allowance for unstable trials).

A smaller pilot is available before the full run. Pilot panels and parameters are stored under signature-specific `data/pilots/` and `artifacts/pilots/` folders; they do not replace the full-universe training inputs.

```powershell
& .\.venv\Scripts\python.exe .\01_preprocess_tune.py --max-tickers 25 --trials 2 --folds 2
```

To use a small named subset instead:

```powershell
& .\.venv\Scripts\python.exe .\01_preprocess_tune.py --tickers RELIANCE,TCS,INFY --trials 2 --folds 2
```

For the full Nifty 500 analysis, run without `--max-tickers` or `--tickers`. Use `--refresh` to retry Yahoo Finance downloads even when recent cache entries exist. Some names can still be unavailable or throttled by the upstream data provider; `data/download_report.csv` shows successes, stale-cache use and failures.

### 2. Train once with saved tuned values

```powershell
& .\.venv\Scripts\python.exe .\02_train_transformer.py
```

This loads `artifacts/best_hyperparameters.json`, makes a new chronological train/validation/test split, fits the feature scaler on training history only, purges overlapping forward targets at split boundaries, trains the two-head Transformer, selects its event threshold on validation data, and reports held-out test metrics. It does not rerun Optuna.

### 3. Predict the next horizon

```powershell
& .\.venv\Scripts\python.exe .\03_predict_future.py
```

The default analyzes every ticker present in the prepared panel. To request selected names:

```powershell
& .\.venv\Scripts\python.exe .\03_predict_future.py --tickers RELIANCE,TCS,INFY
```

### 4. Analyze your holdings

Enter stock symbols and share quantities directly:

```powershell
& .\.venv\Scripts\python.exe .\04_portfolio_analyzer.py --positions "RELIANCE=10,TCS=5,INFY=8"
```

Or run without `--positions` and answer the prompt, or provide a CSV with `Ticker,Quantity` columns using `--holdings .\my_holdings.csv`. This reports current position values, each holding's predicted return and event-proxy probability, approximate horizon date, expected rupee gain/loss, portfolio-weighted estimate, historical volatility and drawdown.

## GPU smoke checks

These run on synthetic data and do not download market history:

```powershell
& .\.venv\Scripts\python.exe .\01_preprocess_tune.py --smoke
& .\.venv\Scripts\python.exe .\02_train_transformer.py --smoke
```

The first runs one real Optuna trial through one walk-forward fold. The second runs a training epoch. Both fail if the RTX 3050 is not actually used.

## Outputs and logs

- `data/cache/prices/`: per-symbol validated price cache and metadata
- `data/download_report.csv`: ticker success/failure report
- `data/featured_panel.parquet`: engineered feature panel and targets
- `data/nifty500_optuna.sqlite3`: resumable tuning study
- `data/optuna_trials_search_v3_folds1.csv`: current search-version trial metrics (default one-fold run)
- `artifacts/best_hyperparameters.json`: tuned settings used by training
- `artifacts/nifty500_transformer.pt`: GPU-trained model and its training-only scaler
- `artifacts/training_metrics.json`, `artifacts/test_predictions.csv`
- `artifacts/future_predictions.csv`, `artifacts/portfolio_forecast.csv`
- `logs/`: preprocessing, tuning, training and prediction logs

## Leakage and class balance choices

Each tuning fold fits its own scaler using only feature rows available by the final training anchor. Training samples whose forward target date reaches the validation period are purged. The final model uses its own train-only scaler and keeps validation and test periods chronological. Event loss uses a capped positive class weight, and tuning scores include average precision and normalized return MAE; raw accuracy is not used as the selection objective. Validation selects the event probability threshold, and the test period is not used for that choice.

The rolling 90th-percentile threshold is configurable in `config.json`; the model still may have weak event precision or miss real market moves. Inspect precision, recall, F1, average precision and return error in `artifacts/training_metrics.json` before relying on any result. Yahoo Finance data, current index membership, survivorship bias and corporate action adjustments also limit historical conclusions.
