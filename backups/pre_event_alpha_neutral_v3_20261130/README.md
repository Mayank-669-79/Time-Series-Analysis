# Nifty 50 Event Return Project

The current update adds a direction-focused binary head alongside return regression.

This version uses the supplied historical event list to learn from **observed post-event Nifty 50 and stock returns**. It replaces the old daily price-movement proxy as the active workflow. The original project files and previous results are preserved in a dated backup when this version is copied into the Desktop project.

## What the model learns

The supplied CSV has 155 event rows but contains no realized return column and no event-ticker column. It includes 'expected_nifty_direction' and 'synthetic_impact_score_1_to_5'; those values are subjective/synthetic and are retained for audit only. They are never used as training targets or model features.

The project derives price outcomes from daily closes:

- An event date is mapped to the first available Nifty 50 trading session on or after the entered date.
- The model sees the preceding 30 market sessions, the broad event category, and the instrument identity.
- Its target is the instrument's observed close-to-close return over the five trading sessions after the effective event session.
- The event return file also reports observed 1-session and 20-session returns where those prices are available.
- Broad market events create one sample for the Nifty 50 index and each current Nifty 50 stock. A company-results event creates a sample only for the issuer named in the event title when it can be matched to the constituent list.

Rows without enough historical data for the lookback or five-session outcome are logged in 'data/events/skipped_event_rows.csv'. Events before the Nifty 50 base date (3 November 1995) cannot have Nifty 50 realized returns. The downloaded Yahoo Finance index record in this environment began on 17 September 2007, so events before that date need earlier official index prices to enter the training set. Put an official Nifty 50 historical CSV export at 'data/events/official_nifty50_history.csv'; the loader accepts 'Date', 'Open', 'High', 'Low', and 'Close' columns. Official index history is available from [NSE Indices Historical Data](https://www.niftyindices.com/reports/historical-data). The official Nifty 50 factsheet lists its November 1995 base date and April 1996 launch date: [Nifty 50 factsheet](https://www.niftyindices.com/Factsheet/ind_nifty50.pdf).

Yahoo Finance may return empty or stale data for individual symbols. Per-symbol caches, retries and a download report are used. Failed rows are surfaced rather than treated as zero returns. 'data/events/price_download_report.csv' records coverage.

## Chronological test design

The usable unique event dates are sorted chronologically. The first 70% are the development period; Optuna TPE tunes only inside that period using one later, chronological validation block. The last 30% form the held-out test period. Events on the same date stay together, and five-session labels that cross a split boundary are purged. The test rows are not used in tuning or early stopping.

The model reports return-regression metrics (MAE, RMSE, R²) and direction metrics (row hit rate, event-date-weighted hit rate, and balanced accuracy). It compares direction with training-majority and category-majority baselines as well as comparing returns with a training-period median-return baseline. The future forecast's sigmoid up score is uncalibrated and should not be read as a reliable probability.

There are only 155 event descriptions, and issuer-specific earnings events are sparse. The effective event sample count is smaller when price coverage or market history is missing. Treat per-stock estimates with fewer than 10 matching training examples as low support. Historical current constituents are also not point-in-time membership, so older broad-event stock samples have survivorship bias.

## Windows setup and GPU check

Open this folder in VS Code. In its PowerShell terminal:

~~~powershell
.\setup.ps1 -OpenVSCode
~~~

The setup creates '.venv' if it is missing, installs the CUDA PyTorch wheel and project requirements, then runs an actual CUDA matrix operation on the required RTX 3050. It stops if CUDA or the expected card is unavailable; it will not silently run tuning/training on CPU. A CUDA Toolkit installation is not needed because the PyTorch wheel includes its CUDA runtime.

Verify the card at any time:

~~~powershell
& .\.venv\Scripts\python.exe .\gpu_check.py
~~~

The former notebook used TensorFlow, but TensorFlow's supported native-Windows GPU path ended after version 2.10. This local pipeline uses CUDA-enabled PyTorch for the RTX 3050 instead. See [TensorFlow's native Windows notes](https://www.tensorflow.org/install/pip#windows-native) and [PyTorch's install selector](https://pytorch.org/get-started/locally/).

## Run the four steps

### 1. Prepare event returns and tune with TPE

~~~powershell
& .\.venv\Scripts\python.exe .\01_preprocess_tune.py --trials 30
~~~

This loads 'data/events/nifty50_major_events.csv', downloads or reuses the Nifty 50 index and current constituents' price histories, derives actual event-window returns, saves the sample panel, makes the chronological 70:30 split, and tunes the Transformer with Optuna's TPE sampler to maximize event-date-weighted direction hit rate. The model has a direct binary direction head plus a return-regression head; its combined loss weights dates equally so a broad event expanded across 50 stocks does not dominate training. TPE searches small widths, attention-head counts, layer counts, dropout, learning rate, batch size, weight decay and direction-loss weight sized for 6 GB of VRAM. The Optuna database is resumable; use the same command to continue a partially completed study. '--refresh' requests a refresh/backfill even when caches exist.

Outputs include:

- 'data/events/realized_event_returns.csv': realized 1-, 5-, and 20-session price responses
- 'data/events/event_stock_samples.csv': the actual rows and five-session regression targets
- 'data/events/event_stock_samples.npz': model tensors
- 'data/events/event_optuna.sqlite3' and 'data/events/optuna_event_trials.csv': resumable TPE history
- 'artifacts/event_model/best_hyperparameters.json': selected values and split metadata
- 'artifacts/event_model/event_data_report.json': eligible rows, split dates, and caveats

For a quick GPU check without data downloads or model artifacts:

~~~powershell
& .\.venv\Scripts\python.exe .\01_preprocess_tune.py --smoke
~~~

### 2. Fit and evaluate on the untouched 30%

~~~powershell
& .\.venv\Scripts\python.exe .\02_train_transformer.py
~~~

This fits the tuned architecture on the full 70% chronological training portion, with its epoch count selected during tuning. It reports held-out test metrics and a training-period median baseline, then saves 'artifacts/event_model/nifty50_event_transformer.pt' and 'artifacts/event_model/test_event_stock_predictions.csv'. Run the test step once for the selected model; repeated tuning choices should be made without using the test results.

### 3. Forecast the listed future events

~~~powershell
& .\.venv\Scripts\python.exe .\03_predict_future.py
~~~

The starter list is 'data/events/future_events.csv'. It includes the RBI MPC meeting windows scheduled for 2–4 December 2026 and 3–5 February 2027, as listed in the [RBI's official 2026–27 meeting schedule](https://www.rbi.org.in/scripts/FS_PressRelease.aspx?prid=62422). The first meeting day is used as a scenario date because that schedule does not state the decision day or time. Edit the file whenever an event becomes dated or changes; fill 'affected_ticker' for a company-specific event.

You can also enter one event directly:

~~~powershell
& .\.venv\Scripts\python.exe .\03_predict_future.py --event-date 2027-02-05 --event-name "RBI policy decision scenario" --category "Monetary policy / rates"
~~~

For one company-specific event:

~~~powershell
& .\.venv\Scripts\python.exe .\03_predict_future.py --event-date 2027-02-05 --event-name "TCS quarterly results scenario" --category "Corporate earnings / results" --ticker TCS
~~~

Predictions are written to 'artifacts/event_model/future_event_forecasts.csv'. Use '--tickers RELIANCE,TCS,INFY' to restrict a broad event forecast or '--use-cache' to avoid refreshing local prices.

### 4. Open the portfolio interface

~~~powershell
& .\.venv\Scripts\python.exe .\04_portfolio_analyzer.py
~~~

The window has a searchable Nifty 50 stock selector, share quantities, scheduled-event choices, and editable fields for a new event. It displays each holding's expected five-session return, an approximate validation-error band, estimated rupee P&L, historical support count, and portfolio total. Results are saved as 'artifacts/event_model/portfolio_event_forecast.csv' and a JSON summary.

## Data and interpretation cautions

- The source events are historical descriptions with mixed date/source quality. 'data_status' is kept with each return observation for review.
- Return labels are calculated from adjusted daily price data. A price response around an event is an association, not proof that the event caused the move.
- The model estimates event-category responses from history. It cannot know the surprise component, market expectations, event details, or future news.
- Company earnings data in the supplied file cover only a few issuers and dates; company-specific forecasts may have low support.
- Return bands use validation residuals as an approximate uncertainty range. They are not formal confidence guarantees.
- The portfolio P&L applies estimated percentage returns to current cached closing prices and entered share counts. It does not include taxes, fees, dividends, trades, or intraday moves.
- The current constituent list is a snapshot, not historical point-in-time membership. It is downloaded from the official [Nifty 50 constituent CSV](https://www.niftyindices.com/IndexConstituent/ind_nifty50list.csv); refresh it periodically.
- The model is a research tool, not investment advice. Do not interpret an expected return above zero as a recommendation to buy or an expected return below zero as a recommendation to sell.

## Preserved legacy work

'config_nifty500_legacy.json' preserves the previous daily price-proxy tuning settings. 'project_core.py', the earlier pilot artifacts, the Nifty 500 price panel and its Optuna database are left in place, but the four numbered scripts now run the event-dataset workflow described here. A dated copy of the prior entry scripts and README is kept under 'backups/' when the update is installed.
