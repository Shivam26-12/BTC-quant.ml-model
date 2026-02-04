 PS-04 — Bitcoin Quantitative Intelligence Platform

Multi-Horizon Price Forecasting & Trading System

This project builds a two-layer professional quantitative system for Bitcoin:

Layer	Purpose
Task-1	High-resolution statistical price forecasting (minute-level)
Task-2	ML-driven trading engine optimized for better risk management

The two tasks together form a complete institutional-grade trading pipeline:

Forecast → Risk → Execution → Evaluation

📁 Project Structure
PS-04-BTC-Quant/
│
├── data/
│   ├── Daily/
│   │   └── BTC-Daily.csv
│   │
│   └── minutely/
│       ├── BTC-2017min.csv
│       ├── BTC-2018min.csv
│       ├── BTC-2019min.csv
│       ├── BTC-2020min.csv
│       └── BTC-2021min.csv
│
├── model_task1.py        ← Minute-level price prediction (ElasticNet)
├── model_task2.py        ← Daily ML trading system (AutoGluon)
│
├── results/
│   ├── task1_predictions.csv
│   ├── task1_real_vs_pred.png
│   ├── task1_cumulative_error.png
│   ├── task1_error_hist.png
│   ├── task1_correlation.png
│   └── BTC_DAILY_SHARPE_2.0_sharpe_optimized.png
│
└── README.md

🔧 Installation
1️⃣ Create environment
python -m venv venv

2️⃣ Activate

Windows:

venv\Scripts\activate


Linux / Mac:

source venv/bin/activate

3️⃣ Install dependencies
pip install pandas numpy scikit-learn matplotlib seaborn pandas_ta_classic autogluon

🚀 How to Run
Run Task-1 (Price Prediction Engine)
python model_task1.py

Run Task-2 (Trading & Sharpe Engine)
python model_task2.py


All outputs are automatically saved into the results/ folder.

🧠 TASK-1 — High-Frequency Price Prediction

This module predicts Bitcoin minute-level prices using log-returns, which is the industry standard.

Why log-returns?

Raw price is non-stationary and unpredictable.
Log-returns are stable:

r_t = ln(P_t / P_(t-1))


This makes the series:
- stationary  
- scale invariant  
- volatility-aware  

The model predicts `r_t`, and we reconstruct the price using:

P̂_t = P_(t-1) × exp(r̂_t)

Features used
Feature	Meaning

lag_1 … lag_20	----  last 20 minute returns
roll_mean_10  ----	short-term momentum
roll_std_10	 ---- volatility
ElasticNet ---- selects only useful lags

This allows the model to learn:

Micro-trend persistence,Volatility clustering,Short-term momentum

Train / Test split
Period	Use
2017 → June 2021	Training
July → Dec 2021	Test (unseen)

This guarantees zero data leakage.

Outputs
File	Meaning
task1_predictions.csv ----	Minute-by-minute real vs predicted price
task1_real_vs_pred.png ----	Price tracking
task1_cumulative_error.png ----	Error growth over time
task1_error_hist.png ----	Distribution of mistakes
task1_correlation.png ----	Prediction vs real scatter

These prove bias, variance, stability, and tracking quality.

💹 TASK-2 — Institutional Trading Engine

Task-2 turns machine-learning predictions into real capital growth.

It uses AutoGluon to predict 5-day forward returns on daily BTC data.

ML Inputs
Indicator	Purpose
RSI	momentum
EMA50 / EMA200	trend
ATR	volatility
ADX	trend strength

Target:

5-day forward return
5-day forward return
Trading logic

The model does NOT blindly trade.
It passes through a risk engine:

Rule	Purpose
ADX > 25 ---- only strong trends
Prediction > threshold ----	only high confidence
Stop-loss = 2% ----	drawdown control
Max holding = 5 days -----	prevent drift
Leverage = 3 --- controlled growth

This mimics hedge-fund execution.

Performance Metrics

Task-2 outputs:

Metric	Meaning
Total Return	portfolio growth
Sharpe Ratio	risk-adjusted performance
Max Drawdown	worst capital loss
Final Balance	capital after test

And saves:

BTC_DAILY_SHARPE_2.0_sharpe_optimized.png

which compares:

Buy-and-hold and ML trading engine


🧪 Why this system is valid

This pipeline follows real quantitative finance rules:

✔ Stationary targets (returns)
✔ Time-based train/test
✔ No future leakage
✔ Risk-adjusted evaluation
✔ Separate prediction & execution layers

This is how:
Trading firms,Hedge funds,Crypto market makers
build models.

🏁 Summary
It is a two-layer professional crypto-quant platform:
Layer	What it does
Task-1	Learns minute-level market structure
Task-2	Converts ML signals into capital

Together they form:
Forecast → Risk → Execute → Measure