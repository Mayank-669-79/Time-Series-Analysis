# Research basis for the Optuna search space

The Nifty 500 model is a price-derived event-proxy classifier with a return-regression head. No paper located here is an exact replication of that task or dataset. The ranges below borrow the hyperparameter families and scale from closely related financial stock forecasting and Transformer/TPE work, then keep the run small enough for a 6 GB RTX 3050.

## Closest financial-stock study

* **An AutoML Approach for Multi-Echelon Forecasting of Semiconductor Stock Prices Using Recurrent-Based Models: A Study of Financial Dynamics and Demand Shock Propagation** (2026), [Applied Sciences / MDPI](https://www.mdpi.com/1999-4893/19/10/864). This evaluates vanilla and hybrid Transformers on semiconductor stock/index series, uses Optuna TPE, 20 startup trials and 30 trials for vanilla Transformers, and reports tuned model widths, heads, layers, dropout, learning rate, batch size, and L2/weight decay. Its reported TPE vanilla-Transformer learning rates are approximately 0.00010–0.00077; batches are 16–64; widths 32–128; heads 2–8; and depths 1–4. The paper also uses Huber loss for return errors. This is the primary basis for the revised search bounds and the 20-trial TPE startup period.

## Matching Transformer tuning procedure

* **Tabular Transformer classification study**, KSU Journal of Engineering Sciences, 28(4), 2025, [article PDF](https://jes.ksu.edu.tr/en/download/article-file/5190101). It uses Optuna TPE with a median pruner and tunes the same structural/training families used here: model dimension, head count, encoder layers, feed-forward width, dropout, learning rate, weight decay and batch size. It selects by validation macro-F1 with early stopping. Its tabular problem differs from financial sequences, so it supports the parameter families and validation discipline rather than direct numerical transfer.

## Project mapping

| Search setting | Project range | Research basis / local constraint |
|---|---:|---|
| Model dimension | 32, 64, 96, 128 | Stock Transformer study reports 32–128 |
| Attention heads | 2, 4, 8 (only divisible choices) | Stock Transformer study reports 2–8; invalid divisibility is rejected |
| Feed-forward width | 64, 128, 192, 256 | Fixed categorical choices across trials for Optuna compatibility; includes narrower bottleneck candidates and stays within the laptop's memory budget |
| Encoder layers | 1–4 | Reported stock Transformer depths span 1–4 |
| Dropout | 0.10–0.40 | Based on reported Transformer regularization settings |
| Learning rate | 0.0001–0.001, log sampled | Covers the stock study's approximately 0.00010–0.00077 TPE vanilla-Transformer results, with a modest upper margin |
| Batch size | 16, 32, 64 | Reported stock Transformer batches; also bounded for 6 GB VRAM |
| Weight decay | 0.000001–0.0003, log sampled | Extends modestly above the stock-transformer values while staying bounded |
| TPE startup trials / total | 20 / 30 completed | Matches the stock study's TPE startup and vanilla Transformer trial counts |

The previous failed configuration sampled a learning rate of about 0.00271, above the reported TPE vanilla-Transformer learning rates in the closest stock study. The revised ceiling reduces that risk. It does not guarantee predictive quality; the walk-forward validation metrics must still be reviewed.
