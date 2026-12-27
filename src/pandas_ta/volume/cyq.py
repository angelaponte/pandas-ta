# -*- coding: utf-8 -*-
from numba import njit
from numpy import full, isnan, nan, zeros
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import v_pos_default, v_series
from pandas_ta.utils._result import finish
from pandas_ta.utils._windows import v_sizes



@njit(cache=True, error_model="numpy")
def nb_cyq(high, low, close, turnover, cost, step):
    """```held``` is the part of the shares that was bought at each price, a
    multiple of ```step```. On each bar, the turnover changes hands at the
    prices between the low and the high, most of them around the average."""
    m = close.size
    winner, price = full(m, nan), full(m, nan)
    first, last = nan, nan
    for i in range(m):
        if not isnan(high[i] + low[i]):
            first = low[i] if isnan(first) else min(first, low[i])
            last = high[i] if isnan(last) else max(last, high[i])
    if isnan(first):
        return winner, price

    base = round(first / step)
    held = zeros(round(last / step) - base + 1)
    started = False
    for i in range(m):
        if isnan(high[i] + low[i] + close[i] + turnover[i]):
            continue
        a, b = round(low[i] / step) - base, round(high[i] / step) - base
        peak = round((high[i] + low[i] + close[i]) / 3 / step) - base
        peak = min(max(peak, a), b)
        # A triangle with its base from a - 0.5 to b + 0.5
        total = 0.0
        for j in range(a, b + 1):
            total += _weight(j, a, peak, b)
        part = min(max(turnover[i], 0.0), 1.0) if started else 1.0
        started = True
        for j in range(held.size):
            held[j] *= 1 - part
        for j in range(a, b + 1):
            held[j] += part * _weight(j, a, peak, b) / total

        below = accumulated = 0.0
        found = False
        for j in range(held.size):
            if base + j <= close[i] / step + 1e-9:
                below += held[j]
            accumulated += held[j]
            if not found and accumulated >= cost - 1e-12:
                price[i], found = (base + j) * step, True
        winner[i] = min(below, 1.0)
    return winner, price


@njit(cache=True, error_model="numpy")
def _weight(j, a, peak, b):
    """Average height of the triangle at the price ```j```"""
    left, right = peak - a + 0.5, b - peak + 0.5
    if j < peak:
        return (j - a + 0.5) / left
    if j > peak:
        return (b - j + 0.5) / right
    # The average of both sides of the peak
    return 1 - 0.125 / left - 0.125 / right


def cyq(
    high: Series, low: Series, close: Series, turnover: Series,
    cost: IntFloat = None, step: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Cost Distribution (CYQ, "Chips")

    Estimates at which prices the current holders bought their shares. On each
    bar, the shares that change hands get the prices of that bar.

    Sources:
        * [polars_ta](https://github.com/wukan1986/polars_ta)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        turnover (pd.Series): Part of the shares that change hands on each
            bar, from ```0``` to ```1```: ```volume / shares```
        cost (float): Part of the shares, from ```0``` to ```1```, for the
            second column. Default: ```0.5```
        step (float): Size of the price intervals. A smaller one is more
            precise and slower. Default: ```0.2%``` of the first close
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: the part of the shares with a profit at the
            current close, and the price that ```cost``` of the shares were
            bought at or below

    Note:
        ```high```, ```low``` and ```close``` have to be adjusted for splits.
        It starts with all of the shares at the prices of the first bar, so
        the first results are not precise.
    """
    # Validate
    high = v_series(high, 1)
    low = v_series(low, 1)
    close = v_series(close, 1)
    turnover = v_series(turnover, 1)

    if high is None or low is None or close is None or turnover is None:
        return
    if close.count() == 0:
        return

    cost = float(v_pos_default(cost, 0.5))
    if cost > 1:
        cost = 0.5
    _step = v_pos_default(step, 0)
    if _step <= 0:
        _step = 0.002 * abs(close.dropna().iloc[0])
    if not _step > 0 or (high.max() - low.min()) / _step > 1_000_000:
        return  # The prices are zero, or the table would be too large

    # Calculate
    np_close = close.to_numpy()
    np_high, np_low = high.to_numpy(), low.to_numpy()
    np_turnover = turnover.to_numpy()
    v_sizes(np_close, np_high, np_low, np_turnover)
    winner, price = nb_cyq(np_high, np_low, np_close, np_turnover, cost, _step)

    # Offset, Fill, Name and Category
    data = {f"CYQw_{cost}": winner, f"CYQc_{cost}": price}
    return finish(data, f"CYQ_{cost}", "volume", close.index, offset, kwargs)
