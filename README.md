# Nifty 50 Event Return and Portfolio Scenario Project

This project studies the price response around the supplied historical event dates, tunes a compact Transformer on the RTX 3050, forecasts a user-entered future event scenario, and estimates the impact on a Nifty 50 stock portfolio.

## What changed in model v3

- **Market-adjusted targets:** for every event, the model learns the five-session Nifty 50 return and the stock's five-session return above or below Nifty 50. A portfolio stock's estimated absolute return is the modeled Nifty return plus the modeled stock excess return.
- **Three outcomes:** the stock's market-relative outcome is DOWN, NEUTRAL, or UP. The neutral band is calculated from training data only, using the 30th percentile of absolute excess returns and clipped to 0.25–1.00%.
- **Known event context:** the model receives event category and small, auditable keyword flags from the event title. These describe only text available when a scenario is entered. The supplied expected-direction and synthetic-impact columns remain excluded because their timing and provenance cannot be verified.
- **More reliable model selection:** each TPE trial still uses one chronological validation block. The top three configurations are then compared on three expanding, date-grouped validation windows with a five-session label-boundary purge. Majority, logistic-regression, and gradient-boosting baselines are reported on those windows.

The project does not manufacture news labels or event surprises. The target values are historical price reactions around event dates, so they are proxies and do not establish that the event caused the movement.

## Input files and saved data

- Historical event descriptions: `data/events/nifty50_major_events.csv`
- Future scenario list: `data/events/future_events.csv`
- Current Nifty 50 constituent list: `nifty50_constituents_current.csv`
- Downloaded price cache: `data/events/price_cache/`
- Realized event windows and sample panel: `data/events/realized_event_returns.csv` and `data/events/event_stock_samples.csv`
- TPE database and trial export: `data/events/event_optuna.sqlite3` and `data/events/optuna_event_trials.csv`
- Versioned v3 model, metrics, forecasts, and validation comparisons: `artifacts/event_model/`

The input CSV contains 155 event rows, but the usable count changes with price coverage and becomes multiple event/instrument samples when a broad event is matched to the index and stocks. The report records both counts. Missing prices are skipped and listed; a failed ticker is never converted into a zero return.

## Windows setup and GPU check

Open this folder in VS Code. In its PowerShell terminal:

```powershell
.\setup.ps1 -OpenVSCode
```

This creates or reuses `.venv`, installs the CUDA-enabled PyTorch wheel and requirements, then runs a real CUDA operation. The scripts require the NVIDIA RTX 3050; they stop with an actionable error if it is unavailable rather than silently switching to CPU.

To verify GPU access later:

```powershell
& .\.venv\Scripts\python.exe .\gpu_check.py
```

This project uses CUDA PyTorch because TensorFlow no longer supports its native Windows CUDA path after TensorFlow 2.10.

## Run the four project steps

### 1. Build event outcomes and tune

```powershell
& .\.venv\Scripts\python.exe .\01_preprocess_tune.py --trials 30
```

The script refreshes/reuses local Nifty 50 prices, builds same-date Nifty and stock observations, calculates raw and excess five-session outcomes, writes a chronological 70:30 split by unique event dates, and runs TPE. It saves best settings to `artifacts/event_model/best_hyperparameters.json`.

After the 30 single-block trials, it checks the top three settings on three expanding validation windows within the development period. That extra selection step can take additional time. Results are saved to `artifacts/event_model/walk_forward_model_comparison.csv` and `.json`. To fetch prices again, add `--refresh`.

For a short CUDA/model smoke check without downloading data:

```powershell
& .\.venv\Scripts\python.exe .\01_preprocess_tune.py --smoke
```

### 2. Fit the selected model and compare it

```powershell
& .\.venv\Scripts\python.exe .\02_train_transformer.py
```

The final fit uses only the first 70% chronological development period. It reports stock-return MAE/RMSE, three-class balanced accuracy and macro-F1, plus a training-median return baseline and majority/logistic/tree direction baselines. Test predictions are saved as `test_event_stock_predictions_v3.csv`, the report as `event_test_metrics_v3.json`, and the checkpoint as `nifty50_event_transformer_v3.pt`. The older v2 outputs are preserved.

### 3. Forecast entered future events

```powershell
& .\.venv\Scripts\python.exe .\03_predict_future.py
```

Edit `data/events/future_events.csv`, or enter a one-off scenario:

```powershell
& .\.venv\Scripts\python.exe .\03_predict_future.py --event-date 2027-02-05 --event-name "RBI policy decision scenario" --category "Monetary policy / rates" --tickers RELIANCE,TCS,INFY
```

Forecasts are written to `artifacts/event_model/future_event_forecasts_v3.csv`. The output separates predicted Nifty movement, stock excess return, combined stock return, and relative DOWN/NEUTRAL/UP class. Class scores are uncalibrated.

### 4. Open the portfolio interface

```powershell
& .\.venv\Scripts\python.exe .\04_portfolio_analyzer.py
```

Enter holdings from the current Nifty 50 list, choose a listed event or provide a scenario, and review expected five-session returns, approximate return bands, estimated rupee impact, support counts, and relative performance class. Results are saved as `portfolio_event_forecast_v3.csv` and a JSON summary in `artifacts/event_model/`.

## Reading the evaluation correctly

The final test is chronological and separates event dates, but this same date window was already examined in earlier v2 development. The v3 model itself is new, yet its reported test score is **exploratory, not an untouched blind estimate**. A genuinely prospective evaluation needs later event dates that have not yet been used.

### Latest local run

The 30-trial v3 search completed on the RTX 3050. The selected Transformer averaged **36.8% balanced accuracy** across three expanding validation windows; logistic regression averaged 36.6%, and histogram gradient boosting averaged 35.1%. On the later chronological test window, the Transformer had **24.8% three-class balanced accuracy** and 31.6% row accuracy. The logistic and tree baselines reached 36.3% and 37.4% balanced accuracy on that same test period. For raw stock returns, Transformer MAE was 3.93% versus 4.56% for the training-median baseline, while R² was -0.098. These numbers do not support a claim that the Transformer is a strong direction classifier or a profitable strategy; they are included so the limitations are visible.

There are only about 99 distinct usable historical event dates in the reported data, despite thousands of expanded event/instrument rows. Rows from one event are related, so date-grouped metrics and walk-forward stability matter more than a large row count. If logistic regression or the tree baseline beats the Transformer across windows, report that plainly; a Transformer is not automatically better because it is more complex.

## Data limits to say clearly in a demo

- An event-date price response is a proxy for impact, not the actual event surprise, market expectation, or causal effect.
- Event-title features are simple keyword flags; they do not read news articles or know whether a result/policy was better or worse than expected.
- Supplied expected-direction and synthetic-impact fields are not used as model labels or features because their forecast-time provenance is unknown.
- Nifty constituent membership is a current snapshot, so older stock comparisons have survivorship bias. Historical constituent membership is not available in this dataset.
- Nifty and stock prices may have incomplete early history. See `data/events/price_download_report.csv` and `data/events/skipped_event_rows.csv`.
- Low-support stock/category estimates should be treated cautiously. Return bands are empirical residual ranges, not guaranteed confidence intervals.
- This is a research/demo tool, not investment advice.

