# -*- coding: utf-8 -*-
# Adapted from Wickra (MIT License), rewritten in Python with changes. See
# THIRD_PARTY_LICENSES.
"""Trailing stops from the R community"""
from numba import njit
from numpy import ceil, floor, full, isnan, maximum, minimum, nan, where
from pandas import DataFrame, Series
from pandas_ta._typing import Array, DictLike, Int, IntFloat
from pandas_ta.utils import v_lowerbound, v_pos_default
from pandas_ta.utils._arrays import (
    deviation,
    divide,
    first_price,
    rma,
    shift,
    sma,
    total,
    v_arrays,
    wilder_atr
)
from pandas_ta.utils._result import finish

__all__ = [
    "atr_ratchet",
    "kase_devstop",
    "ma_stop",
    "nrtr",
    "renko_stop",
    "safezone",
    "step_stop",
    "time_stop",
    "volty_stop",
    "yoyo",
]


@njit(cache=True)
def nb_ratchet(close, long_stop, short_stop, below):
    """A stop that never moves away from the price. It changes to the other
    side when the ```close``` crosses it. The first one is below the price
    unless ```below``` is not True and the price is under it."""
    m = close.size
    stops, directions = full(m, nan), full(m, nan)
    stop = direction = 0.0
    for i in range(m):
        if isnan(close[i]) or isnan(long_stop[i]) or isnan(short_stop[i]):
            continue
        if direction == 0:
            direction = 1.0 if below or close[i] >= long_stop[i] else -1.0
            stop = long_stop[i] if direction > 0 else short_stop[i]
        elif direction > 0:
            stop = max(stop, long_stop[i])
            if close[i] < stop:
                direction, stop = -1.0, short_stop[i]
        else:
            stop = min(stop, short_stop[i])
            if close[i] > stop:
                direction, stop = 1.0, long_stop[i]
        stops[i], directions[i] = stop, direction
    return stops, directions


@njit(cache=True)
def nb_extreme_stop(close, high, low, band, fixed):
    """A stop at a distance from the highest or lowest price of the trend. If
    ```fixed```, it does not move away when the band gets wider."""
    m = close.size
    stops, directions = full(m, nan), full(m, nan)
    stop = direction = extreme = 0.0
    for i in range(m):
        if isnan(close[i]) or isnan(band[i]) or isnan(high[i]) or isnan(low[i]):
            continue
        if direction == 0:
            direction, extreme, stop = 1.0, high[i], high[i] - band[i]
        elif direction > 0:
            extreme = max(extreme, high[i])
            stop = max(stop, extreme - band[i]) if fixed else extreme - band[i]
            if close[i] < stop:
                direction, extreme, stop = -1.0, low[i], low[i] + band[i]
        else:
            extreme = min(extreme, low[i])
            stop = min(stop, extreme + band[i]) if fixed else extreme + band[i]
            if close[i] > stop:
                direction, extreme, stop = 1.0, high[i], high[i] - band[i]
        stops[i], directions[i] = stop, direction
    return stops, directions


def atr_ratchet(
    high: Series, low: Series, close: Series, length: Int = None,
    multiplier: IntFloat = None, step: IntFloat = None, offset: Int = None,
    **kwargs: DictLike
) -> DataFrame:
    """ATR Ratchet

    Perry Kaufman's stop that moves towards the price by a part of the Average
    True Range on every bar, also if the price does not move.

    Sources:
        * Perry J. Kaufman, "Trading Systems and Methods"

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```14```
        multiplier (float): Average True Ranges between the ```close``` and the first
            stop. Default: ```3.0```
        step (float): Part of the Average True Range that it moves per bar.
            Default: ```0.05```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: stop and direction: 1 if it is below the
            price, or -1
    """
    # Validate
    length = v_pos_default(length, 14)
    multiplier = v_pos_default(multiplier, 3.0)
    step = v_pos_default(step, 0.05)
    data = v_arrays(length, high, low, close)
    if data is None:
        return

    # Calculate
    h, l, c = data
    stop, direction = nb_atr_ratchet(c, wilder_atr(h, l, c, length), multiplier, step)
    _props = f"_{length}_{multiplier}_{step}"

    # Offset, Fill, Name and Category
    data = {
        f"ATRR{_props}": stop,
        f"ATRRd{_props}": direction
    }
    return finish(data, f"ATRR{_props}", "trend", high.index, offset, kwargs)


@njit(cache=True)
def nb_atr_ratchet(close, atr, mult, step):
    m = close.size
    stops, directions = full(m, nan), full(m, nan)
    stop = direction = 0.0
    for i in range(m):
        if isnan(close[i]) or isnan(atr[i]):
            continue
        stop += direction * step * atr[i]
        if direction == 0 or (stop - close[i]) * direction > 0:
            direction = -1.0 if direction > 0 else 1.0
            stop = close[i] - direction * mult * atr[i]
        stops[i], directions[i] = stop, direction
    return stops, directions


def safezone(
    high: Series, low: Series, close: Series, length: Int = None,
    multiplier: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Elder's SafeZone Stop

    Alexander Elder's stop outside of the noise: its distance from the low is
    some times the average part of the bars that was below the previous low,
    and the same for the highs in a downtrend.

    Sources:
        * Alexander Elder, "Come Into My Trading Room", 2002

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```10```
        multiplier (float): Multiple of the average noise. Default: ```2.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: stop and direction: 1 if it is below the
            price, or -1
    """
    # Validate
    length = v_pos_default(length, 10)
    multiplier = v_pos_default(multiplier, 2.0)
    data = v_arrays(length+1, high, low, close)
    if data is None:
        return

    # Calculate
    h, l, c = data
    down = where(isnan(shift(l) - l), nan, maximum(shift(l) - l, 0))
    up = where(isnan(h - shift(h)), nan, maximum(h - shift(h), 0))
    down = divide(total(down, length), total(1.0 * (down > 0), length), 0)
    up = divide(total(up, length), total(1.0 * (up > 0), length), 0)
    stop, direction = nb_ratchet(c, l - multiplier * down, h + multiplier * up, True)
    _props = f"_{length}_{multiplier}"

    # Offset, Fill, Name and Category
    data = {
        f"SAFEZ{_props}": stop,
        f"SAFEZd{_props}": direction
    }
    return finish(data, f"SAFEZ{_props}", "trend", high.index, offset, kwargs)


def kase_devstop(
    high: Series, low: Series, close: Series, length: Int = None,
    std: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Kase Dev Stop

    Cynthia Kase's stop with a distance from the best price of the trend that
    is the average range of two bars plus some of its standard deviations.

    Sources:
        * Cynthia A. Kase, "Trading with the Odds", 1996

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        std (float): The number of deviations. She uses ```0```, ```1```,
            ```2.2``` and ```3.6```. Default: ```1.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: stop and direction: 1 if it is below the
            price, or -1
    """
    # Validate
    length = v_lowerbound(length, 1, 20)
    std = v_pos_default(std, 1.0)
    data = v_arrays(length+1, high, low, close)
    if data is None:
        return

    # Calculate
    h, l, c = data
    ranges = maximum(h, shift(h)) - minimum(l, shift(l))
    band = sma(ranges, length) + std * deviation(ranges, length, 1)
    stop, direction = nb_extreme_stop(c, h, l, band, True)
    _props = f"_{length}_{std}"

    # Offset, Fill, Name and Category
    data = {
        f"KDEV{_props}": stop,
        f"KDEVd{_props}": direction
    }
    return finish(data, f"KDEV{_props}", "trend", high.index, offset, kwargs)


def volty_stop(
    high: Series, low: Series, close: Series, length: Int = None,
    multiplier: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Volty Stop

    A stop at some Average True Ranges from the best ```close``` of the trend.
    If the range gets wider, it moves away from the price.

    Sources:
        * Cynthia A. Kase, "Trading with the Odds", 1996

    See Also:
        ```vstop```

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```14```
        multiplier (float): Multiple of the Average True Range. Default: ```3.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: stop and direction: 1 if it is below the
            price, or -1
    """
    # Validate
    length = v_pos_default(length, 14)
    multiplier = v_pos_default(multiplier, 3.0)
    data = v_arrays(length, high, low, close)
    if data is None:
        return

    # Calculate
    h, l, c = data
    band = multiplier * wilder_atr(h, l, c, length)
    stop, direction = nb_extreme_stop(c, c, c, band, False)
    _props = f"_{length}_{multiplier}"

    # Offset, Fill, Name and Category
    data = {
        f"VOLTY{_props}": stop,
        f"VOLTYd{_props}": direction
    }
    return finish(data, f"VOLTY{_props}", "trend", high.index, offset, kwargs)


def ma_stop(
    close: Series, length: Int = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Modified Moving Average Stop

    A stop on Wilder's average of the price that does not move away from the
    price.

    See Also:
        ```rma```

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```14```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: stop and direction: 1 if it is below the
            price, or -1
    """
    # Validate
    length = v_pos_default(length, 14)
    data = v_arrays(length, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    average = rma(c, length)
    stop, direction = nb_ratchet(c, average, average, False)

    # Offset, Fill, Name and Category
    data = {
        f"MASTOP_{length}": stop,
        f"MASTOPd_{length}": direction
    }
    return finish(data, f"MASTOP_{length}", "trend", close.index, offset, kwargs)


def nrtr(
    close: Series, percent: IntFloat = None, offset: Int = None,
    **kwargs: DictLike
) -> DataFrame:
    """Nick Rypock Trailing Reverse

    Konstantin Kopyrkin's stop at a percentage from the best ```close``` of the
    trend. It is also known as Percentage Trailing Stop.

    Parameters:
        close (pd.Series): ```close``` Series
        percent (float): Distance in percent of the price. Default: ```5.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: stop and direction: 1 if it is below the
            price, or -1
    """
    # Validate
    percent = v_pos_default(percent, 5.0)
    data = v_arrays(1, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    part = percent / 100
    stop, direction = nb_ratchet(c, c * (1 - part), c * (1 + part), True)

    # Offset, Fill, Name and Category
    data = {
        f"NRTR_{percent}": stop,
        f"NRTRd_{percent}": direction
    }
    return finish(data, f"NRTR_{percent}", "trend", close.index, offset, kwargs)


def step_stop(
    close: Series, step: IntFloat = None, offset: Int = None,
    **kwargs: DictLike
) -> DataFrame:
    """Step Trailing Stop

    A stop at the multiples of a step, at least one step from the ```close```.

    Parameters:
        close (pd.Series): ```close``` Series
        step (float): Size of the steps. If it is 0, 2% of the first
            ```close```. Default: ```0.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: stop and direction: 1 if it is below the
            price, or -1
    """
    # Validate
    step = v_pos_default(step, 0.0)
    data = v_arrays(1, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    size = _size(c, step)
    below, above = floor((c - size) / size) * size, ceil((c + size) / size) * size
    stop, direction = nb_ratchet(c, below, above, True)

    # Offset, Fill, Name and Category
    data = {
        f"STEPS_{step}": stop,
        f"STEPSd_{step}": direction
    }
    return finish(data, f"STEPS_{step}", "trend", close.index, offset, kwargs)


def _size(x: Array, size: IntFloat) -> IntFloat:
    """2% of the first price if there is no size"""
    return size if size > 0 else 0.02 * abs(first_price(x))


def renko_stop(
    close: Series, brick: IntFloat = None, offset: Int = None,
    **kwargs: DictLike
) -> DataFrame:
    """Renko Trailing Stop

    A stop one brick from the last one of a Renko chart. So it only moves if
    the ```close``` is at least one brick further.

    See Also:
        ```renko```

    Parameters:
        close (pd.Series): ```close``` Series
        brick (float): Size of the bricks. If it is 0, 2% of the first
            ```close```. Default: ```0.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: stop and direction: 1 if it is below the
            price, or -1
    """
    # Validate
    brick = v_pos_default(brick, 0.0)
    data = v_arrays(1, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    stop, direction = nb_renko_stop(c, _size(c, brick))

    # Offset, Fill, Name and Category
    data = {
        f"RENKOS_{brick}": stop,
        f"RENKOSd_{brick}": direction
    }
    return finish(data, f"RENKOS_{brick}", "trend", close.index, offset, kwargs)


@njit(cache=True)
def nb_renko_stop(close, brick):
    m = close.size
    stops, directions = full(m, nan), full(m, nan)
    last, direction = nan, 1.0
    for i in range(m):
        if isnan(close[i]):
            continue
        if isnan(last):
            last = close[i]
        elif (close[i] - last) * direction < -brick:
            last, direction = close[i], -direction
        else:
            count = floor((close[i] - last) * direction / brick)
            last += direction * brick * max(count, 0.0)
        stops[i], directions[i] = last - direction * brick, direction
    return stops, directions


def yoyo(
    high: Series, low: Series, close: Series, length: Int = None,
    multiplier: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Yo-Yo Exit

    A stop for long trades, some Average True Ranges below the ```close```.
    After the price falls below it, it stays there until the price is that
    distance above it, and then the next trade starts.

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```14```
        multiplier (float): Multiple of the Average True Range. Default: ```3.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: stop, and 1 in a trade or 0
    """
    # Validate
    length = v_pos_default(length, 14)
    multiplier = v_pos_default(multiplier, 3.0)
    data = v_arrays(length, high, low, close)
    if data is None:
        return

    # Calculate
    h, l, c = data
    stop, trade = nb_yoyo(c, multiplier * wilder_atr(h, l, c, length))
    _props = f"_{length}_{multiplier}"

    # Offset, Fill, Name and Category
    data = {
        f"YOYO{_props}": stop,
        f"YOYOt{_props}": trade
    }
    return finish(data, f"YOYO{_props}", "trend", high.index, offset, kwargs)


@njit(cache=True)
def nb_yoyo(close, band):
    m = close.size
    stops, trades = full(m, nan), full(m, nan)
    stop, trade = nan, 1.0
    for i in range(m):
        if isnan(close[i]) or isnan(band[i]):
            continue
        if isnan(stop):
            stop = close[i] - band[i]
        elif trade == 0:
            if close[i] > stop + band[i]:
                stop, trade = close[i] - band[i], 1.0
        elif close[i] < stop:
            trade = 0.0
        else:
            stop = max(stop, close[i] - band[i])
        stops[i], trades[i] = stop, trade
    return stops, trades


def time_stop(
    entries: Series, length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Time Stop

    How much of the time of a trade is over: the bars since the last entry,
    divided by the largest number of bars. The trade ends when it is 1.

    See Also:
        ```tsignals``` for the entries

    Parameters:
        entries (pd.Series): 1 on the bar of each entry, and otherwise 0
        length (int): Bars of a trade. Default: ```20```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is empty before the first entry
    """
    # Validate
    length = v_pos_default(length, 20)
    data = v_arrays(1, entries)
    if data is None:
        return

    # Calculate
    x_entries = data[0]
    x = x_entries
    bars = nb_bars_since(where(isnan(x), 0, x) != 0)

    # Offset, Fill, Name and Category
    return finish(
        minimum(bars / length, 1), f"TIMESTOP_{length}", "trend",
        entries.index, offset, kwargs
    )


@njit(cache=True)
def nb_bars_since(event):
    """The number of bars since the event, with its own bar"""
    result = full(event.size, nan)
    bars = nan
    for i in range(event.size):
        bars = 1.0 if event[i] else bars + 1
        result[i] = bars
    return result
