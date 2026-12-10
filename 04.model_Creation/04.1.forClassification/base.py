from pydantic import BaseModel

class BaseSchema(BaseModel):
    last_price : float
    open : float
    high : float
    low : float
    volume : float
    last_return : float
    return_3d: float
    returnvola_3d: float
    volume_3d: float
    volumevola_3d: float
    return_7d: float
    returnvola_7d: float
    volume_7d: float
    volumevola_7d: float
    return_14d: float
    returnvola_14d: float
    volume_14d: float
    volumevola_14d: float
    return_21d: float
    returnvola_21d: float
    volume_21d: float
    volumevola_21d: float
    return_30d: float
    returnvola_30d: float
    volume_30d: float
    volumevola_30d: float
    return_60d: float
    returnvola_60d: float
    volume_60d: float
    volumevola_60d: float
    return_90d: float
    returnvola_90d: float
    volume_90d: float
    volumevola_90d: float
    sma_7: float
    sma_14: float
    sma_30: float
    sma_50: float
    sma_90: float
    sma_200: float
    ema_12: float
    ema_26: float
    macd: float
    macd_signal: float
    rsi_14: float
    bb_upper_20: float
    bb_lower_20: float
    bb_width_20:float

