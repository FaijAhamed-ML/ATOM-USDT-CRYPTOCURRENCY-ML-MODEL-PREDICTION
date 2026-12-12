# ATOM-USDT Cryptocurrency ML Model Prediction

Hi, I'm **Faij Ahamed**, an AI/ML Engineering student. This is my individual project where I try to predict the **next-day movement of the ATOM/USDT coin** using supervised machine learning, and then serve the final models as small REST APIs.

> **NOTE:** this project is for learning only. It is **NOT financial advice**. Please don't trade real money with it. (The models can't beat guessing, more on that below.)

---

## What is this project about?

I have daily ATOM data (**2,436 rows, 2020-01-26 to 2026-09-26**) with price, volume and lots of technical indicators (RSI, MACD, Bollinger bands, moving averages, rolling returns and so on).

I tried to answer two questions:

1. **Classification:** will tomorrow close UP or DOWN? (`target_direction`)
2. **Regression:** how much will the price change tomorrow? (`target_next_return`)

## The honest result (read this first)

The models did **not** find a usable signal, and that's actually the main lesson of the project. Daily crypto returns are mostly noise.

Final models on the untouched test set (447 days, 2025-07-07 to 2026-09-26):

| Task | Final model | Test result | Baseline | Verdict |
|---|---|---|---|---|
| Classification (up/down) | Tuned SVC | Accuracy **46.5%**, ROC-AUC **0.475** | Always predict the majority class: **52.8%** | Worse than the baseline |
| Regression (next-day return) | Ridge (alpha = 1000) | RMSE **0.0369**, R² **-0.005** | Predict a 0 return: RMSE **0.0368** | Same as the baseline |

- A binomial test of the SVC accuracy against a 50% coin flip gives **p = 0.93**, so there is no evidence it's better than guessing.
- The Ridge model's predictions barely move (std about 0.0045 vs real returns with std about 0.037). It basically predicts "about zero" every day.

My main learnings: **always compare with a baseline**, and **always split time series by time**.

## Folder structure

```
ATOM-USDT-CRYPTOCURRENCY-ML-MODEL-PREDICTION
|-- 01.data
|   |-- raw/ATOM_USD_ML_features.csv          <- original dataset
|-- 02.notebook
|   |-- 01.data_PreProcessing.ipynb
|   |-- 02.feature_Engineering.ipynb
|   |-- 03.model_Selection/                   <- one notebook per algorithm (8 total) + evalu.py
|   |   |-- 01.DECISTION_TREE.ipynb
|   |   |-- 02.random_forest.ipynb
|   |   |-- 03.XG-Boost_.ipynb
|   |   |-- 04.ridge_and_lasso_regression.ipynb
|   |   |-- 05.polynomial_regresstion.ipynb
|   |   |-- 06.logistic_Regression.ipynb
|   |   |-- 07.knn.ipynb
|   |   |-- 08.SVM.ipynb                      <- includes the GridSearchCV tuning
|   |-- 03.model_selection.ipynb              <- compares all models, picks the top ones
|-- 03.results
|   |-- eda_visualizations/                   <- all the plots (PNG)
|   |-- logs/                                 <- CV scores for every model (CSV)
|   |-- outputs/                              <- engineered/preprocessed CSVs, X_train, X_test, y_train, y_test
|-- 04.model_Creation
|   |-- 04.1.forClassification/               <- SVC + FastAPI app (port 5001)
|   |-- 04.2.forRegression/                   <- Ridge + FastAPI app (port 5012)
|-- complete_pipeline_classification.ipynb    <- whole classification flow in one notebook
|-- complete_pipeline_regression.ipynb        <- whole regression flow in one notebook
|-- The_Final_Report.pdf
|-- readme.md
```

## Steps I followed

1. **Preprocessing:** checked data types, duplicates (none), date order and daily gaps (every gap is exactly 1 day). Missing values only appear at the start of the series because of rolling windows like `sma_200` (the biggest is 199 rows). Dropped the constant `symbol` column.
2. **Feature engineering:** raw prices are bad for models because ATOM was about $44 at its peak and about $1.8 now. So I replaced price levels with **ratios**: price vs moving averages, MACD histogram / price, Bollinger position, candle wicks, volume ratios, lag returns, and sin/cos for day-of-week and month. That gave 42 features.
3. **Train/test split by TIME:** first 80% oldest days for training, newest 20% for testing. No shuffling, because a random split leaks the future.
4. **Feature filter:** dropped features with correlation above 0.95 to another one (`ema_gap`, `macd_norm`, `body_pct`), leaving **39 features**.
5. **Model selection:** tried 8 algorithm families on both tasks using 5-fold `TimeSeriesSplit` on the training set only.
6. **Hyper-parameter tuning:** `GridSearchCV` with `TimeSeriesSplit` (scored by ROC-AUC) for the SVC; validation curves for the others.
7. **Final models:** SVC for classification and Ridge for regression, saved as `.pkl` files.
8. **Evaluation:** the test set was used only once, at the end, against simple baselines.
9. **Interface:** two small FastAPI apps with a `/predict` endpoint (tested with Postman).

## Data info

| | rows | dates |
|---|---|---|
| raw data | 2,436 | 2020-01-26 to 2026-09-26 |
| train | 1,787 | 2020-08-15 to 2025-07-06 |
| test | 447 | 2025-07-07 to 2026-09-26 |

- 39 features after feature engineering and the correlation filter.
- Target balance: 49.3% UP days in train, 47.2% UP days in test.
- Daily return volatility dropped a lot between the periods (std 0.058 in train vs 0.037 in test), so the test period is a calmer market than what the models learned from.

## Model selection results (5-fold time-series CV on the training set)

**Classification** (higher is better, 0.5 = random):

| Model | Accuracy | ROC-AUC |
|---|---|---|
| SVM (tuned) | 0.510 | **0.530** |
| Random Forest | 0.517 | 0.525 |
| XGBoost | 0.514 | 0.517 |
| SVM (default) | 0.509 | 0.513 |
| Decision Tree | 0.508 | 0.513 |
| KNN | 0.489 | 0.508 |
| Logistic Regression | 0.508 | 0.507 |

**Regression** (lower RMSE is better; R² near 0 means no better than predicting the mean):

| Model | RMSE | R² |
|---|---|---|
| Ridge | **0.0496** | -0.010 |
| Random Forest | 0.0498 | -0.021 |
| SVR (tuned) | 0.0501 | -0.041 |
| KNN | 0.0503 | -0.046 |
| XGBoost | 0.0516 | -0.085 |
| Polynomial Regression | 0.0526 | -0.115 |
| Decision Tree | 0.0532 | -0.177 |
| SVR (default) | 0.0677 | -1.216 |
| Lasso | 0.0807 | -1.768 |

Almost everything sits within one standard deviation of a coin flip / constant prediction, so the differences are mostly noise.

## How to run

Each model folder is its own small project. Using `pip`:

```bash
# classification API
cd 04.model_Creation/04.1.forClassification
pip install -r requirement.txt pydantic
python app.py            # runs on http://127.0.0.1:5001

# regression API (use another terminal)
cd 04.model_Creation/04.2.forRegression
pip install -r requirements.txt pydantic
python app.py            # runs on http://127.0.0.1:5012
```

(There is also a `pyproject.toml` + `uv.lock` in each folder if you prefer `uv sync`. Python 3.12+ and scikit-learn 1.9+ were used.)

To retrain a model, run `model_training.py` (classification) or `model_creation.py` (regression) from inside its folder. This rewrites `svc_model.pkl` / `ridge_model.pkl`.

To re-run the whole analysis, open the notebooks in order: `01` -> `02` -> `03.model_Selection/*` -> `03.model_selection` -> `04.model_Creation`.

### Calling the API

`POST /predict` with the **39 engineered features** (not raw prices) as JSON:

```json
{
  "last_return": 0.012,
  "return_3d": 0.025,
  "returnvola_3d": 0.018,
  "return_7d": -0.015,
  "returnvola_7d": 0.024,
  "return_14d": 0.042,
  "returnvola_14d": 0.031,
  "return_21d": 0.019,
  "returnvola_21d": 0.029,
  "return_30d": 0.064,
  "returnvola_30d": 0.036,
  "return_60d": 0.112,
  "returnvola_60d": 0.042,
  "return_90d": 0.085,
  "returnvola_90d": 0.048,
  "rsi_14": 58.4,
  "bb_width_20": 0.054,
  "high_low_range_pct": 0.027,
  "price_to_sma_7": 0.008,
  "price_to_sma_14": 0.016,
  "price_to_sma_30": 0.032,
  "price_to_sma_50": 0.045,
  "price_to_sma_90": 0.071,
  "price_to_sma_200": 0.105,
  "macd_hist_norm": 0.0018,
  "bb_position": 0.68,
  "upper_wick": 0.006,
  "lower_wick": 0.004,
  "vol_ratio_7": 1.18,
  "vol_ratio_30": 1.25,
  "log_vol_change": 0.07,
  "ret_lag1": 0.009,
  "ret_lag2": -0.004,
  "ret_lag3": 0.011,
  "dow_sin": -0.9749,
  "dow_cos": -0.2225,
  "month_sin": -0.5,
  "month_cos": 0.866,
  "is_weekend": 1
}
```

- Classification returns `{"prediction": "The stock price is expected to go up."}` or `"...go down."`
- Regression returns `{"prediction": <expected next-day return as a decimal>}`

## Known issues (I'm keeping it honest)

- **The saved SVC and the notebook's best SVC are different.** In `08.SVM.ipynb` the grid search picked `C=100, poly kernel`; re-running the grid in `model_training.py` gave `C=0.1, rbf kernel, gamma=0.01, class_weight="balanced"`, and that's the one inside `svc_model.pkl`. With ROC-AUC this close to 0.5, both are basically noise.
- **Extra index column in the model-selection notebooks.** `X_train.csv` was saved with its index, so the `03.model_Selection` notebooks loaded it as a 40th column called `Unnamed: 0` (a row counter). The final models in `04.model_Creation` use the clean 39 features, but the CV numbers in `03.results/logs` should be re-run with `index_col=0`.
- **Last row target.** The newest day has no "tomorrow" yet, and the preprocessing filled its missing target with the mean, so it was treated as a labelled row (1 of 447 test rows). It should be kept aside as the "latest" row to predict instead.
- **Warnings.** The `.pkl` files were saved with scikit-learn 1.10, and the apps pass NumPy arrays to pipelines fitted on DataFrames, so you may see version / feature-name warnings. Pinning the same scikit-learn version removes the first one.
- **No walk-forward backtest.** Everything is one single train/test split, so there are no confidence intervals.

## sudgest to improve later

- Add more features (sentiment, on-chain data, Bitcoin price)
- Try LSTM / proper time-series models
- Walk-forward validation instead of one split
- Try other coins too
- Build a nicer front-end for the API

## Tools used

Python, pandas, NumPy, scikit-learn, XGBoost, matplotlib, seaborn, FastAPI, Uvicorn, Postman, Jupyter

## Author

**Faij Ahamed** - AI/ML Engineering student
