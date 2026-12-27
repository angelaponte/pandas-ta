# -*- coding: utf-8 -*-
from numba import njit
from numpy import full, nan
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.ma import ma
from pandas_ta.utils import (
    non_zero_range,
    v_drift,
    v_mamode,
    v_offset,
    v_pos_default,
    v_series
)


@njit(cache=True)
def nb_kama(x, sc, start, value):
    """```sc``` is the smoothing constant of each bar, and ```value``` the
    average of the bar before ```start```."""
    m = x.size
    result = full(m, nan)
    result[start - 1] = value
    for i in range(start, m):
        result[i] = sc[i] * x[i] + (1 - sc[i]) * result[i - 1]
    return result


def kama(
    close: Series, length: Int = None, fast: Int = None, slow: Int = None,
    mamode: str = None, drift: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Kaufman's Adaptive Moving Average

    This indicator, by Perry Kaufman, attempts to find the overall trend by
    adapting to volatility.

    Sources:
        * [stockcharts](https://stockcharts.com/school/doku.php?id=chart_school:technical_indicators:kaufman_s_adaptive_moving_average)
        * [tradingview](https://www.tradingview.com/script/wZGOIz9r-REPOST-Indicators-3-Different-Adaptive-Moving-Averages/)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```10```
        fast (int): Fast MA period. Default: ```2```
        slow (int): Slow MA period. Default: ```30```
        mamode (str): See ```help(ta.ma)```. Default: ```"sma"```
        drift (int): Difference amount. Default: ```1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 10)
    fast = v_pos_default(fast, 2)
    slow = v_pos_default(slow, 30)
    drift = v_drift(drift)
    # The first bar with an efficiency ratio
    start = length + drift - 1
    close = v_series(close, max(fast, slow, start))

    if close is None:
        return

    mamode = v_mamode(mamode, "sma")
    offset = v_offset(offset)

    # fillna is only applied to the final result
    _kwargs = {k: v for k, v in kwargs.items() if k not in ["fillna", "length"]}

    # Calculate
    def weight(length: int) -> float:
        return 2 / (length + 1)

    fr = weight(fast)
    sr = weight(slow)

    abs_diff = non_zero_range(close, close.shift(length)).abs()
    peer_diff = non_zero_range(close, close.shift(drift)).abs()
    peer_diff_sum = peer_diff.rolling(length).sum()
    er = abs_diff / peer_diff_sum
    x = er * (fr - sr) + sr
    sc = x * x

    average = ma(mamode, close.iloc[drift - 1:], length=length, **_kwargs)
    if average is None or average.isna().all():
        return  # Not enough data

    # Starts with the first value of the moving average. Some of them need
    # more bars than length.
    m, first = close.size, int(average.notna().to_numpy().argmax())
    start = max(start, first + drift)
    if sc.notna().any():
        start = max(start, int(sc.notna().to_numpy().argmax()))
    result = nb_kama(
        close.to_numpy(), sc.to_numpy(), start, average.iloc[start - drift]
    )

    kama = Series(result, index=close.index)

    # Offset
    if offset != 0:
        kama = kama.shift(offset)

    # Fill
    if "fillna" in kwargs:
        kama.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    kama.name = f"KAMA_{length}_{fast}_{slow}"
    kama.category = "overlap"

    return kama
