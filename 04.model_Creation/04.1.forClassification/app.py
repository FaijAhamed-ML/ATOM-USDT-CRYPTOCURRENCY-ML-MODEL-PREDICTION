import uvicorn
from fastapi import FastAPI
from base import BaseSchema
import numpy as np
import pickle
import pandas as pd

app = FastAPI()
pikle_in = open("classifier.pkl", "rb")
classifier = pickle.load(pikle_in)

@app.post("/predict")
def predict(data: BaseSchema):
    data_dict = data.dict()
    last_price = data_dict['last_price']
    date = data_dict['date']
    open = data_dict['open']
    high = data_dict['high']
    low = data_dict['low']
    volume = data_dict['volume']
    last_return = data_dict['last_return']
    return_3d = data_dict['return_3d']
    returnvola_3d = data_dict['returnvola_3d']
    volume_3d = data_dict['volume_3d']
    volumevola_3d = data_dict['volumevola_3d']
    return_7d = data_dict['return_7d']
    returnvola_7d = data_dict['returnvola_7d']
    volume_7d = data_dict['volume_7d']
    volumevola_7d = data_dict['volumevola_7d']
    return_14d = data_dict['return_14d']
    returnvola_14d = data_dict['returnvola_14d']
    volume_14d = data_dict['volume_14d']
    volumevola_14d = data_dict['volumevola_14d']
    return_21d = data_dict['return_21d']
    returnvola_21d = data_dict['returnvola_21d']
    volume_21d = data_dict['volume_21d']
    volumevola_21d = data_dict['volumevola_21d']
    return_30d = data_dict['return_30d']
    returnvola_30d = data_dict['returnvola_30d']
    volume_30d = data_dict['volume_30d']
    volumevola_30d = data_dict['volumevola_30d']
    return_60d = data_dict['return_60d']
    returnvola_60d = data_dict['returnvola_60d']
    volume_60d = data_dict['volume_60d']
    volumevola_60d = data_dict['volumevola_60d']
    return_90d = data_dict['return_90d']
    returnvola_90d = data_dict['returnvola_90d']
    volume_90d = data_dict['volume_90d']
    volumevola_90d = data_dict['volumevola_90d']
    sma_7 = data_dict['sma_7']
    sma_14 = data_dict['sma_14']
    sma_30 = data_dict['sma_30']
    sma_50 = data_dict['sma_50']
    sma_90 = data_dict['sma_90']
    sma_200 = data_dict['sma_200']
    ema_12 = data_dict['ema_12']
    ema_26 = data_dict['ema_26']
    macd = data_dict['macd']
    macd_signal = data_dict['macd_signal']
    rsi_14 = data_dict['rsi_14']
    bb_upper_20 = data_dict['bb_upper_20']
    bb_lower_20 = data_dict['bb_lower_20']
    bb_width_20 = data_dict['bb_width_20']

    prediction = classifier.predict(['last_price', 'date', 'open', 'high', 'low', 'volume', 'last_return', 'return_3d', 'returnvola_3d', 'volume_3d', 'volumevola_3d', 'return_7d', 'returnvola_7d', 'volume_7d', 'volumevola_7d', 'return_14d', 'returnvola_14d', 'volume_14d', 'volumevola_14d', 'return_21d', 'returnvola_21d', 'volume_21d', 'volumevola_21d', 'return_30d', 'returnvola_30d', 'volume_30d', 'volumevola_30d', 'return_60d', 'returnvola_60d', 'volume_60d', 'volumevola_60d', 'return_90d', 'returnvola_90d', 'volume_90d', 'volumevola_90d', 'sma_7', 'sma_14', 'sma_30', 'sma_50', 'sma_90', 'sma_200', 'ema_12', 'ema_26', 'macd', 'macd_signal', 'rsi_14', 'bb_upper_20', 'bb_lower_20', 'bb_width_20'])

    if prediction > 0.5:
        return {"prediction": "The stock price is expected to go up."}
    else:
        return {"prediction": "The stock price is expected to go down."}

    