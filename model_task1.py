import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
import seaborn as sns

# ==============================
# 0. Create results folder
# ==============================
os.makedirs("results", exist_ok=True)

# ==============================
# 1. Load all BTC CSV files
# ==============================
files = [
    "data/minutely/BTC-2017min.csv",
    "data/minutely/BTC-2018min.csv",
    "data/minutely/BTC-2019min.csv",
    "data/minutely/BTC-2020min.csv",
    "data/minutely/BTC-2021min.csv"
]

df_list = [pd.read_csv(f) for f in files]
data = pd.concat(df_list, ignore_index=True)

# ==============================
# 2. Fix timestamp
# ==============================
data.rename(columns={"date": "Timestamp", "close": "Close"}, inplace=True)
data["Timestamp"] = pd.to_datetime(data["Timestamp"])
data = data.sort_values("Timestamp").reset_index(drop=True)

# ==============================
# 3. Log returns (better target)
# ==============================
data["Return"] = np.log(data["Close"] / data["Close"].shift(1))

# ==============================
# 4. Feature engineering (stronger, still simple)
# ==============================
def add_features(df, lags=20):
    df = df.copy()
    for i in range(1, lags + 1):
        df[f"lag_{i}"] = df["Return"].shift(i)
    df["roll_mean_10"] = df["Return"].rolling(10).mean()
    df["roll_std_10"]  = df["Return"].rolling(10).std()
    return df

data = add_features(data)
data.dropna(inplace=True)

# ==============================
# 5. Train / Test split
# ==============================
train = data[data["Timestamp"] < "2021-07-01"]
test  = data[data["Timestamp"] >= "2021-07-01"]

X_cols = [c for c in train.columns if "lag_" in c or "roll_" in c]

X_train = train[X_cols]
y_train = train["Return"]

X_test = test[X_cols]
y_test = test["Return"]

# ==============================
# 6. Scaling
# ==============================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# ==============================
# 7. Train model (better than Ridge)
# ==============================
model = ElasticNet(alpha=0.0005, l1_ratio=0.5, max_iter=5000)
model.fit(X_train, y_train)

# ==============================
# 8. Predict → back to price
# ==============================
pred_return = model.predict(X_test)

pred = test["Close"].shift(1).values * np.exp(pred_return)
y_test_price = test["Close"].values

mse = mean_squared_error(y_test_price[1:], pred[1:])
print("FINAL TEST MSE:", mse)

# Save predictions
pd.DataFrame({
    "Timestamp": test["Timestamp"],
    "Actual": y_test_price,
    "Predicted": pred
}).to_csv("results/task1_predictions.csv", index=False)

# ==============================
# 9. Plot 1: Real vs Predicted (UNCHANGED STYLE)
# ==============================
plt.figure(figsize=(12,5))
plt.plot(y_test_price[:1000], label="Actual")
plt.plot(pred[:1000], label="Predicted")
plt.legend()
plt.title("BTC Price Prediction (Test Set)")
plt.savefig("results/task1_real_vs_pred.png", dpi=300, bbox_inches="tight")
plt.show()

# ==============================
# 10. Cumulative error (UNCHANGED)
# ==============================
test = test.iloc[:len(pred)]
test["SquaredError"] = (y_test_price - pred) ** 2

plt.figure(figsize=(12, 5))
plt.plot(test["Timestamp"], test["SquaredError"].cumsum(), color="red", label="Cumulative MSE")
plt.title("Cumulative Prediction Error (H2 2021)")
plt.ylabel("Cumulative MSE")
plt.xlabel("Date")
plt.grid(True, alpha=0.3)
plt.legend()
plt.savefig("results/task1_cumulative_error.png", dpi=300, bbox_inches="tight")
plt.show()

# ==============================
# 11. Residual distribution (UNCHANGED)
# ==============================
residuals = y_test_price - pred

plt.figure(figsize=(10, 5))
sns.histplot(residuals, kde=True, bins=100, color="purple")
plt.axvline(0, color="black", linestyle="--")
plt.title("Distribution of Prediction Residuals")
plt.xlabel("Price Difference (Actual - Predicted)")
plt.savefig("results/task1_error_hist.png", dpi=300, bbox_inches="tight")
plt.show()

# ==============================
# 12. Actual vs Predicted correlation (UNCHANGED)
# ==============================
plt.figure(figsize=(8, 8))
plt.scatter(y_test_price, pred, alpha=0.1, s=2)
plt.plot(
    [y_test_price.min(), y_test_price.max()],
    [y_test_price.min(), y_test_price.max()],
    "r--", lw=2
)
plt.xlabel("Actual Price (USD)")
plt.ylabel("Predicted Price (USD)")
plt.title("Actual vs Predicted Price Correlation")
plt.savefig("results/task1_correlation.png", dpi=300, bbox_inches="tight")
plt.show()

print("\nAll results saved in the 'results/' folder.")