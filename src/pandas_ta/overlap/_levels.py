# -*- coding: utf-8 -*-
# Adapted from Wickra (MIT License), rewritten in Python with changes. See
# THIRD_PARTY_LICENSES.
"""Levels from the R community"""
from numba import njit
from numpy import full, isnan, nan, where, zeros
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import v_pos_default, v_scalar
from pandas_ta.utils._arrays import (
    divide,
    highest,
    lowest,
    sma,
    total,
    v_arrays
)
from pandas_ta.utils._inputs import skip_missing
from pandas_ta.utils._pivots import nb_is_swing
from pandas_ta.utils._result import finish

__all__ = [
    "murrey",
    "pitchfork",
    "pivot_reversal",
    "vwsr",
]


def pitchfork(
    high: Series, low: Series, length: Int = None, offset: Int = None,
    **kwargs: DictLike
) -> DataFrame:
    """Andrews's Pitchfork

    Alan Andrews's median line, from the first of the last three swings through
    the middle of the other two, with two parallel lines through those.

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        length (int): Bars before and after a swing. Default: ```10```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns: lower, median and upper line

    Note:
        A swing is only known ```length``` bars later, and it is only used
        from then on. So the results are suitable for backtesting.
    """
    # Validate
    length = v_pos_default(length, 10)
    data = v_arrays(2*length+1, high, low)
    if data is None:
        return

    # Calculate
    h, l = data
    lower, median_line, upper = nb_pitchfork(h, l, length)

    # Offset, Fill, Name and Category
    data = {
        f"PFORKl_{length}": lower,
        f"PFORKm_{length}": median_line,
        f"PFORKu_{length}": upper
    }
    return finish(data, f"PFORK_{length}", "overlap", high.index, offset, kwargs)


@njit(cache=True)
def nb_pitchfork(high, low, n):
    m = high.size
    lower, middle, upper = full(m, nan), full(m, nan), full(m, nan)
    bars, prices, kinds = zeros(3), zeros(3), zeros(3)
    count = 0
    for i in range(2 * n, m):
        k = i - n
        top, bottom = nb_is_swing(high, k, n, n, 1), nb_is_swing(low, k, n, n, -1)
        if top != bottom:
            kind, price = (1, high[k]) if top else (-1, low[k])
            if count == 0 or kinds[2] != kind:
                bars[:2], prices[:2], kinds[:2] = bars[1:], prices[1:], kinds[1:]
                count += 1
                bars[2], prices[2], kinds[2] = k, price, kind
            elif kind * price > kind * prices[2]:
                bars[2], prices[2] = k, price
        if count >= 3 and not isnan(high[i] + low[i]):
            slope = (prices[1] + prices[2]) / 2 - prices[0]
            slope /= (bars[1] + bars[2]) / 2 - bars[0]
            line = prices[0] + slope * (i - bars[0])
            a = prices[1] - prices[0] - slope * (bars[1] - bars[0])
            b = prices[2] - prices[0] - slope * (bars[2] - bars[0])
            lower[i], middle[i], upper[i] = line + min(a, b), line, line + max(a, b)
    return lower, middle, upper


@skip_missing
def pivot_reversal(
    high: Series, low: Series, close: Series, left: Int = None,
    right: Int = None, scalar: IntFloat = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Pivot Reversal

    1 when the ```close``` crosses above the last swing high and -1 when it
    crosses below the last swing low, otherwise 0.

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        left (int): Bars before a swing. Default: ```4```
        right (int): Bars after a swing. Default: ```2```
        scalar (float): Value of a cross above. Default: ```1.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column

    Note:
        A swing is only known ```right``` bars later, and it is only used
        from then on. So the results are suitable for backtesting.
    """
    # Validate
    left = v_pos_default(left, 4)
    right = v_pos_default(right, 2)
    scalar = v_scalar(scalar, 1.0)
    data = v_arrays(left+right+1, high, low, close)
    if data is None:
        return

    # Calculate
    h, l, c = data
    result = nb_pivot_reversal(h, l, c, left, right)

    # Offset, Fill, Name and Category
    return finish(
        scalar * result, f"PREV_{left}_{right}", "overlap", high.index, offset,
        kwargs
    )


@njit(cache=True)
def nb_pivot_reversal(high, low, close, left, right):
    result = full(close.size, nan)
    top = bottom = last = nan
    for i in range(close.size):
        if i >= left + right:
            k = i - right
            if nb_is_swing(high, k, left, right, 1):
                top = high[k]
            if nb_is_swing(low, k, left, right, -1):
                bottom = low[k]
            if not isnan(close[i]):
                result[i] = 0.0
                if close[i] > top and last <= top:
                    result[i] = 1.0
                if close[i] < bottom and last >= bottom:
                    result[i] = -1.0
        if not isnan(close[i]):
            last = close[i]
    return result


def murrey(
    high: Series, low: Series, length: Int = None, offset: Int = None,
    **kwargs: DictLike
) -> DataFrame:
    """Murrey Math Lines

    T. Henning Murrey's lines at each eighth of the range of the period. The
    lines at 0/8, 4/8 and 8/8 are the strongest ones.

    Sources:
        * T. Henning Murrey, "Murrey Math Trading System for all Traded
          Markets"

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        length (int): The period. Default: ```64```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 9 columns: the lines from 0/8 to 8/8
    """
    # Validate
    length = v_pos_default(length, 64)
    data = v_arrays(length, high, low)
    if data is None:
        return

    # Calculate
    h, l = data
    bottom = lowest(l, length)
    step = (highest(h, length) - bottom) / 8

    # Offset, Fill, Name and Category
    data = {
        f"MML0_{length}": bottom,
        f"MML1_{length}": bottom + step,
        f"MML2_{length}": bottom + 2 * step,
        f"MML3_{length}": bottom + 3 * step,
        f"MML4_{length}": bottom + 4 * step,
        f"MML5_{length}": bottom + 5 * step,
        f"MML6_{length}": bottom + 6 * step,
        f"MML7_{length}": bottom + 7 * step,
        f"MML8_{length}": bottom + 8 * step
    }
    return finish(data, f"MML_{length}", "overlap", high.index, offset, kwargs)


def vwsr(
    high: Series, low: Series, volume: Series, length: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Volume Weighted Support and Resistance

    The averages of the lows and of the highs of the period, where the bars
    with more volume count more.

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        volume (pd.Series): ```volume``` Series
        length (int): The period. Default: ```20```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: support and resistance
    """
    # Validate
    length = v_pos_default(length, 20)
    data = v_arrays(length, high, low, volume)
    if data is None:
        return

    # Calculate
    h, l, v = data
    amount = total(v, length)
    support = divide(total(l * v, length), amount)
    resistance = divide(total(h * v, length), amount)
    support = where(amount == 0, sma(l, length), support)
    resistance = where(amount == 0, sma(h, length), resistance)

    # Offset, Fill, Name and Category
    data = {
        f"VWSRs_{length}": support,
        f"VWSRr_{length}": resistance
    }
    return finish(data, f"VWSR_{length}", "overlap", high.index, offset, kwargs)
