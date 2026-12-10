import uvicorn
from fastapi import FastAPI
from base import BaseSchema
import numpy as np
import pickle
import pandas as pd

app = FastAPI()
pikle_in = open("svc_model.pkl", "rb")
classifier = pickle.load(pikle_in)

@app.post("/predict")
def predict(data: BaseSchema):
    data_dict = data.dict()
    last_price = data_dict['last_price']
    return_3d = data_dict['return_3d']
    returnvola_3d = data_dict['returnvola_3d']
    return_7d = data_dict['return_7d']
    returnvola_7d = data_dict['returnvola_7d']
    return_14d = data_dict['return_14d']
    returnvola_14d = data_dict['returnvola_14d']
    return_21d = data_dict['return_21d']
    returnvola_21d = data_dict['returnvola_21d']
    return_30d = data_dict['return_30d']
    returnvola_30d = data_dict['returnvola_30d']
    return_60d = data_dict['return_60d']
    returnvola_60d = data_dict['returnvola_60d']
    return_90d = data_dict['return_90d']
    returnvola_90d = data_dict['returnvola_90d']
    rsi_14 = data_dict['rsi_14']
    bb_width_20 = data_dict['bb_width_20']
    high_low_range_pct = data_dict['high_low_range_pct']
    price_to_sma_7 = data_dict['price_to_sma_7']
    price_to_sma_14 = data_dict['price_to_sma_14']
    price_to_sma_30 = data_dict['price_to_sma_30']
    price_to_sma_50 = data_dict['price_to_sma_50']
    price_to_sma_90 = data_dict['price_to_sma_90']
    price_to_sma_200 = data_dict['price_to_sma_200']
    ema_gap = data_dict['ema_gap']
    macd_norm = data_dict['macd_norm']
    macd_hist_norm = data_dict['macd_hist_norm']
    bb_position = data_dict['bb_position']
    body_pct = data_dict['body_pct']
    upper_wick = data_dict['upper_wick']
    lower_wick = data_dict['lower_wick']
    vol_ratio_7 = data_dict['vol_ratio_7']
    vol_ratio_30 = data_dict['vol_ratio_30']
    log_vol_change = data_dict['log_vol_change']
    ret_lag1 = data_dict['ret_lag1']
    ret_lag2 = data_dict['ret_lag2']
    ret_lag3 = data_dict['ret_lag3']
    dow_sin = dataDict ['dow_sin']
    dow_cos = dataDict ['dow_cos']
    month_sin = dataDict ['month_sin']
    month_cos = dataDict ['month_cos']
    is_weekend = dataDict ['is_weekend']

   
    features = np.array([[last_price, return_3d, returnvola_3d, return_7d, returnvola_7d, return_14d, returnvola_14d,
                              return_21d, returnvola_21d, return_30d, returnvola_30d, return_60d, returnvola_60d,
                              return_90d, returnvola_90d, rsi_14, bb_width_20, high_low_range_pct, price_to_sma_7,
                              price_to_sma_14, price_to_sma_30, price_to_sma_50, price_to_sma_90, price_to_sma_200,
                              ema_gap, macd_norm, macd_hist_norm, bb_position, body_pct, upper_wick,
                              lower_wick, vol_ratio_7, vol_ratio_30, log_vol_change,
                              ret_lag1, ret_lag2, ret_lag3,
                              dow_sin, dow_cos,
                              month_sin, month_cos, is_weekend]])
    
    prediction = classifier.predict(features)
    if prediction[0] == 1:
        return {"prediction": "The stock price is expected to go up."}
    else:
        return {"prediction": "The stock price is expected to go down."}

    if __name__ == "__main__":
        uvicorn.run(app, host="127.0.0.1", port=5002)