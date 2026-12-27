# -*- coding: utf-8 -*-
# Adapted from Stock Indicators for .NET (Apache License 2.0), rewritten in Python
# with changes. See THIRD_PARTY_LICENSES.
from numba import njit
from numpy import full, isnan, nan
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_pos_default, v_series
from pandas_ta.utils._result import finish
from .fractal import fractal



@njit(cache=True)
def nb_swings(pivots, max_length):
    """The last pivot, and if it is higher (1) or lower (-1) than the one
    before, unless that was more than ```max_length``` bars earlier"""
    m = pivots.size
    price, trend = full(m, nan), full(m, nan)
    last, last_bar, direction = nan, -1, nan
    for i in range(m):
        if not isnan(pivots[i]):
            if last_bar < 0 or i - last_bar > max_length:
                direction = nan
            elif pivots[i] != last:
                direction = 1.0 if pivots[i] > last else -1.0
            last, last_bar = pivots[i], i
        elif last_bar >= 0 and i - last_bar > max_length:
            direction = nan
        price[i], trend[i] = last, direction
    return price, trend


def swings(
    high: Series, low: Series, left: Int = None, right: Int = None,
    max_length: Int = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Swing Highs and Lows

    The price of the last swing high and swing low, and if they are higher or
    lower than the previous ones: higher highs and higher lows are an uptrend,
    lower highs and lower lows are a downtrend. See also ```fractal```.

    Sources:
        * [Stock Indicators](https://dotnet.stockindicators.dev/indicators/Pivots/)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        left (int): Bars before a swing. Default: ```2```
        right (int): Bars after a swing. Default: ```2```
        max_length (int): A swing is not compared with one that is more bars
            earlier. Default: ```20```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 4 columns: price of the high, price of the low, trend
            of the highs and trend of the lows. The trend is ```1```,
            ```-1``` or empty.

    Note:
        A swing is only known ```right``` bars later, and it starts on that
        bar. So the results are suitable for backtesting.
    """
    # Validate
    left = v_pos_default(left, 2)
    right = v_pos_default(right, 2)
    max_length = v_pos_default(max_length, 20)
    pivots = fractal(high, low, left=left, right=right)

    if pivots is None:
        return

    # Calculate
    highs, high_trend = nb_swings(pivots.iloc[:, 0].to_numpy(), max_length)
    lows, low_trend = nb_swings(pivots.iloc[:, 1].to_numpy(), max_length)

    # Offset, Fill, Name and Category
    _props = f"_{left}_{right}_{max_length}"
    data = {
        f"SWINGh{_props}": highs, f"SWINGl{_props}": lows,
        f"SWINGht{_props}": high_trend, f"SWINGlt{_props}": low_trend
    }
    return finish(data, f"SWING{_props}", "trend", pivots.index, offset, kwargs)
