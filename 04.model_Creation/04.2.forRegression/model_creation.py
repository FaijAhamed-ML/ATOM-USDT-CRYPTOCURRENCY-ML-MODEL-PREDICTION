import pandas as pd
import numpy as np
from numpy import mean
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import pickle

csv='../../01.data/raw/ATOM_USD_ML_features.csv'
df = pd.read_csv(csv, parse_dates=["date"])

df = df.drop(columns=["symbol"]).copy()

df_features = df.columns

df['date'] = pd.to_datetime(df['date'])

# Convert the date column to a real datetime value for chronological sorting
df['date'] = pd.to_datetime(df['date'])

df = df.set_index("date").sort_index()

target_cols = ["target_next_close", "target_next_return"]
feature_cols = [c for c in df.columns if c not in target_cols]
n_before = len(df)
df = df.dropna(subset=feature_cols)            # remove warm-up rows, keep the last unlabeled row

#removing row atget has null values in the dataset
df['target_next_close'] = df['target_next_close'].replace(np.nan, mean(df['target_next_close']))
df['target_next_return'] = df['target_next_return'].replace(np.nan, mean(df['target_next_return']))

ok_ret = np.allclose(df["target_next_return"].iloc[:-1], df["last_return"].shift(-1).iloc[:-1])
ok_close = np.allclose(df["target_next_close"].iloc[:-1], df["last_price"].shift(-1).iloc[:-1])

lab = df.dropna(subset=["target_next_return"])

r = df["target_next_return"]
df["target_direction"] = (r > 0).astype(float).where(r.notna())

keep_as_is = ["last_return", "return_3d", "returnvola_3d", "return_7d", "returnvola_7d", "return_14d", "returnvola_14d",
              "return_21d", "returnvola_21d", "return_30d", "returnvola_30d", "return_60d", "returnvola_60d",
              "return_90d", "returnvola_90d", "rsi_14", "bb_width_20", "high_low_range_pct"]
feat = df[keep_as_is].copy()

for w in [7, 14, 30, 50, 90, 200]:
    feat[f"price_to_sma_{w}"] = df["last_price"] / df[f"sma_{w}"] - 1
feat["ema_gap"] = df["ema_12"] / df["ema_26"] - 1
feat["macd_norm"] = df["macd"] / df["last_price"]
feat["macd_hist_norm"] = (df["macd"] - df["macd_signal"]) / df["last_price"]
feat["bb_position"] = (df["last_price"] - df["bb_lower_20"]) / (df["bb_upper_20"] - df["bb_lower_20"])
feat["body_pct"] = (df["last_price"] - df["open"]) / df["open"]
top = df[["open", "last_price"]].max(axis=1); bottom = df[["open", "last_price"]].min(axis=1)
feat["upper_wick"] = (df["high"] - top) / df["last_price"]
feat["lower_wick"] = (bottom - df["low"]) / df["last_price"]
feat["vol_ratio_7"] = df["volume"] / (df["volume_7d"] / 7)
feat["vol_ratio_30"] = df["volume"] / (df["volume_30d"] / 30)
feat["log_vol_change"] = np.log(df["volume"] / df["volume"].shift(1))
for k in [1, 2, 3]:
    feat[f"ret_lag{k}"] = df["last_return"].shift(k)
feat["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7);  feat["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
feat["month_sin"] = np.sin(2 * np.pi * df["month"] / 12);     feat["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
feat["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
feat = feat.replace([np.inf, -np.inf], np.nan)
full = pd.concat([feat, df[["target_next_return", "target_direction", "target_next_close"]]], axis=1)
feature_names = list(feat.columns)
full = full.dropna(subset=feature_names)

latest = full[full["target_next_return"].isna()]          # today's row: features only

labeled = full.dropna(subset=["target_next_return"]).copy()
labeled["target_direction"] = labeled["target_direction"].astype(int)

target_cols = ["target_next_return", "target_direction", "target_next_close"]

X = labeled[feature_names]
y = labeled[target_cols]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

corr = X_train.corr()

upper = corr.abs().where(np.triu(np.ones(corr.shape), k=1).astype(bool))
to_drop = [c for c in upper.columns if (upper[c] > 0.95).any()]

final_features = [c for c in feature_names if c not in to_drop]
X_train, X_test = X_train[final_features], X_test[final_features]
latest = latest[final_features];

y_reg = y_train["target_next_return"]      

ridge = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1000))])

# Fit the model
ridge.fit(X_train, y_reg)

pickle_out = open("ridge_model.pkl", "wb")
pickle.dump(ridge, pickle_out)
pickle_out.close()