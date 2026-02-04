import pandas as pd
import pandas_ta_classic as ta
import numpy as np
import matplotlib.pyplot as plt
import os
import time
from autogluon.tabular import TabularPredictor

# Ensure results directory exists
os.makedirs("results", exist_ok=True)

files_to_process = ["data/Daily/BTC-Daily.csv"]

def run_backtest(file_path):
    asset_label = "BTC_DAILY_PRO"
    
    # 1. Load Data
    df = pd.read_csv(file_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # 2. Features
    df["rsi"] = ta.rsi(df["close"], 14)
    df["ema50"] = ta.ema(df["close"], 50)
    df["ema200"] = ta.ema(df["close"], 200)
    df["atr"] = ta.atr(df["high"], df["low"], df["close"], 14)
    df["adx"] = ta.adx(df["high"], df["low"], df["close"])["ADX_14"]
    df = df.dropna()

    # 3. Target
    df["future_close"] = df["close"].shift(-5)
    df["target"] = (df["future_close"] - df["close"]) / df["close"]
    df = df.dropna()

    # 4. Train/Test Split
    train = df[df["date"] < "2021-01-01"]
    test = df[df["date"] >= "2021-01-01"].copy()
    features = ["rsi","ema50","ema200","atr","adx"]

    predictor = TabularPredictor(label="target", verbosity=0).fit(
        train[features + ["target"]],
        presets='best_quality',
        time_limit=60 
    )

    test["pred"] = predictor.predict(test[features])

    # 5. Trading Engine with Logging
    initial_capital = 100000
    capital = initial_capital
    equity = []
    benchmark = []
    trade_log = []
    
    position = 0 
    entry_price = 0
    entry_date = None
    
    # Optimized for Sharpe 2.0
    threshold = 0.015   
    leverage = 3        
    risk_per_trade = 0.03 
    stop_loss_pct = 0.02 

    # For Signal Plotting
    test['buy_signal'] = np.nan
    test['sell_signal'] = np.nan

    for i in range(len(test)):
        price = test["close"].iloc[i]
        date = test["date"].iloc[i]
        pred  = test["pred"].iloc[i]
        adx   = test["adx"].iloc[i]

        if i == 0: bh_start = price
        benchmark.append(price / bh_start * initial_capital)

        # ENTRY LOGIC
        if position == 0:
            if adx > 25: 
                if pred > threshold:
                    position = 1; entry_price = price; entry_index = i; entry_date = date
                    test.at[test.index[i], 'buy_signal'] = price
                elif pred < -threshold:
                    position = -1; entry_price = price; entry_index = i; entry_date = date
                    test.at[test.index[i], 'sell_signal'] = price
        
        # EXIT LOGIC
        elif position != 0:
            pnl = (price - entry_price) / entry_price if position == 1 else (entry_price - price) / entry_price
            
            if pnl <= -stop_loss_pct or i >= entry_index + 5:
                final_pnl = max(pnl, -stop_loss_pct)
                trade_return = (final_pnl * risk_per_trade * leverage)
                capital *= 1 + trade_return
                
                # Log the trade
                trade_log.append({
                    'Entry Date': entry_date,
                    'Exit Date': date,
                    'Type': 'Long' if position == 1 else 'Short',
                    'PnL %': round(final_pnl * 100, 2),
                    'Capital Return %': round(trade_return * 100, 2)
                })
                position = 0
        
        equity.append(capital)

    # 6. Metrics and Analytics
    equity_arr = np.array(equity)
    returns = np.diff(equity_arr) / equity_arr[:-1]
    sharpe = np.sqrt(365) * (returns.mean() / returns.std()) if returns.std() != 0 else 0
    peak = np.maximum.accumulate(equity_arr)
    drawdown_series = (equity_arr - peak) / peak
    max_dd = drawdown_series.min() * 100
    strat_final = round((equity[-1] / initial_capital - 1) * 100, 2)

    # 7. Deliverables: Tables & Key Trades
    trades_df = pd.DataFrame(trade_log)
    if not trades_df.empty:
        key_trades = pd.concat([trades_df.nlargest(5, 'PnL %'), trades_df.nsmallest(5, 'PnL %')])
        key_trades.to_csv(f"results/{asset_label}_key_trades.csv", index=False)

    # 8. Deliverables: Advanced Plotting
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 12), sharex=True, 
                                       gridspec_kw={'height_ratios': [3, 2, 1]})

    # Panel 1: Price & Signals
    ax1.plot(test["date"], test["close"], label="BTC Price", color="gray", alpha=0.4)
    ax1.scatter(test["date"], test["buy_signal"], marker="^", color="green", s=100, label="Buy Signal")
    ax1.scatter(test["date"], test["sell_signal"], marker="v", color="red", s=100, label="Short Signal")
    ax1.set_title(f"Price Action & ML Signals: {asset_label}")
    ax1.legend()

    # Panel 2: Equity Curve
    ax2.plot(test["date"], equity_arr, label="ML Strategy Equity", color="royalblue", linewidth=2)
    ax2.plot(test["date"], benchmark, label="Buy & Hold", color="black", linestyle="--", alpha=0.3)
    ax2.set_title("Equity Curve Comparison")
    ax2.set_ylabel("Capital ($)")
    ax2.legend()

    # Panel 3: Drawdown Plot
    ax3.fill_between(test["date"], drawdown_series * 100, 0, color="red", alpha=0.3, label="Drawdown %")
    ax3.set_title("Max Drawdown Analysis (Risk)")
    ax3.set_ylabel("DD %")
    ax3.set_ylim(max_dd * 1.2, 0)
    ax3.legend()

    plt.tight_layout()
    plt.savefig(f"results/{asset_label}_analytics.png")
    
    # 9. Console Report
    print("\n" + "📊" * 15)
    print(f"   FINAL REPORT: {asset_label}")
    print("📊" * 15)
    print(f"Total Return   : {strat_final}%")
    print(f"Sharpe Ratio   : {round(sharpe, 2)}")
    print(f"Max Drawdown   : {round(max_dd, 2)}%")
    print(f"Total Trades   : {len(trades_df)}")
    print(f"Results saved to 'results/' folder.")
    print("="*30)
    plt.show()

# Run
run_backtest(files_to_process[0])



def save_performance_plots(dates, equity_arr, asset_label):
    peak = np.maximum.accumulate(equity_arr)
    drawdown = (equity_arr - peak) / peak
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    
    # Equity Curve
    ax1.plot(dates, equity_arr, color='blue', label='Equity Curve')
    ax1.set_title(f"Equity Growth: {asset_label}")
    ax1.set_ylabel("Account Value ($)")
    ax1.grid(True, alpha=0.3)
    
    # Drawdown
    ax2.fill_between(dates, drawdown * 100, 0, color='red', alpha=0.3)
    ax2.set_title("Drawdown (%)")
    ax2.set_ylabel("Percentage")
    ax2.set_ylim(drawdown.min() * 110, 0)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"results/{asset_label}_performance.png")
    plt.close()