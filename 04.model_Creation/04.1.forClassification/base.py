from pydantic import BaseModel

class BaseSchema(BaseModel):
    last_price : float
    return_3d: float
    returnvola_3d: float
    return_7d: float
    returnvola_7d: float
    return_14d: float
    returnvola_14d: float
    return_21d: float
    returnvola_21d: float
    return_30d: float
    returnvola_30d: float
    return_60d: float
    returnvola_60d: float
    return_90d: float
    returnvola_90d: float
    rsi_14: float
    bb_width_20: float
    high_low_range_pct: float
    price_to_sma_7: float
    price_to_sma_14: float
    price_to_sma_30: float
    price_to_sma_50: float
    price_to_sma_90: float
    price_to_sma_200: float
    ema_gap: float
    macd_norm: float
    macd_hist_norm: float
    bb_position: float
    body_pct: float
    upper_wick: float
    lower_wick: float
    vol_ratio_7: float
    vol_ratio_30: float
    log_vol_change: float
    ret_lag1: float
    ret_lag2:float
    ret_lag3: float
    dow_sin: float
    dow_cos: float
    month_sin: float
    month_cos: float
    is_weekend: bool