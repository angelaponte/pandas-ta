# -*- coding: utf-8 -*-
from numpy import maximum, minimum
from pandas import Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import v_offset, v_pos_default, v_series



def smc_sweep(
    open_: Series, high: Series, low: Series, close: Series,
    length: Int = None, wick_mult: IntFloat = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Liquidity Sweep

    A "Smart Money Concept": the price breaks a recent high or low, but it
    closes back inside of the range with a long wick. ```1``` is a sweep of the
    lows (bullish) and ```-1``` a sweep of the highs (bearish).

    Sources:
        * [pandas-ta-classic](https://github.com/xgboosted/pandas-ta-classic)

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): Period of the recent high and low. Default: ```15```
        wick_mult (float): How many times the wick must be longer than the
            body. Default: ```1.5```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 15)
    wick_mult = v_pos_default(wick_mult, 1.5)
    _length = length + 1
    open_ = v_series(open_, _length)
    high = v_series(high, _length)
    low = v_series(low, _length)
    close = v_series(close, _length)

    if open_ is None or high is None or low is None or close is None:
        return

    offset = v_offset(offset)

    # Calculate
    lowest = low.rolling(length).min().shift(1)
    highest = high.rolling(length).max().shift(1)

    min_wick = wick_mult * (close - open_).abs()
    lower_wick = minimum(open_, close) - low
    upper_wick = high - maximum(open_, close)

    bullish = (low < lowest) & (close > lowest) & (close > open_) \
        & (lower_wick > min_wick)
    bearish = (high > highest) & (close < highest) & (close < open_) \
        & (upper_wick > min_wick)

    sweep = bullish.astype(float) - bearish.astype(float)
    sweep = sweep.where(lowest.notna() & highest.notna() & close.notna())

    # Offset
    if offset != 0:
        sweep = sweep.shift(offset)

    # Fill
    if "fillna" in kwargs:
        sweep.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    sweep.name = f"SMC_SWEEP_{length}_{wick_mult}"
    sweep.category = "momentum"

    return sweep
