# -*- coding: utf-8 -*-
"""Volume indicators: buying and selling pressure, and elastic volume."""
import numpy as np
from numpy import isnan, nan
from pandas import DataFrame, Series

from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import v_lowerbound, v_pos_default
from pandas_ta.utils._arrays import (
    accumulate, deviation, divide, ema, shift, sma, total, v_arrays,
    wilder_atr
)
from pandas_ta.utils._result import finish

__all__ = [
    "basp", "cfi", "evmacd", "evstc", "fve", "pressure", "vpci", "wobv"
]


def basp(
    high: Series, low: Series, close: Series, volume: Series,
    length: Int = None, smooth: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Buying and Selling Pressure

    Where the close is in the range of the bar, compared with the usual
    distances and the usual volume. The buyers lead while the buying pressure
    is above the selling pressure. A ```smooth``` of 20 gives the
    "normalized" version.

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        volume (pd.Series): ```volume``` Series
        length (int): Period of the usual values. Default: ```40```
        smooth (int): Period of the smoothing. Default: ```1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: buying pressure, selling pressure
    """
    # Validate
    length = int(v_lowerbound(length, 1, 40, strict=False))
    smooth = int(v_lowerbound(smooth, 1, 1, strict=False))
    arrays = v_arrays(length, high, low, close, volume)
    if arrays is None:
        return
    h, l, c, v = arrays

    # Calculate
    relative = divide(v, ema(v, length))
    buying, selling = (
        ema(divide(x, ema(x, length)) * relative, smooth)
        for x in (c - l, h - c)
    )

    # Offset, Fill, Name and Category
    _props = f"_{length}_{smooth}"
    data = {f"BASPb{_props}": buying, f"BASPs{_props}": selling}
    return finish(
        data, f"BASP{_props}", "volume", high.index, offset, kwargs
    )


def cfi(
    close: Series, volume: Series, length: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Cumulative Force Index

    The running sum of the smoothed Force Index, which is the change of the
    price multiplied by the volume. It rises while the buyers have more force.

    Sources:
        * After the Force Index of Alexander Elder

    See Also:
        ```efi```

    Parameters:
        close (pd.Series): ```close``` Series
        volume (pd.Series): ```volume``` Series
        length (int): Period of the smoothing. Default: ```10```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = int(v_lowerbound(length, 1, 10, strict=False))
    arrays = v_arrays(length + 1, close, volume)
    if arrays is None:
        return
    c, v = arrays

    # Calculate
    result = accumulate(ema(v * (c - shift(c)), length))

    # Offset, Fill, Name and Category
    return finish(
        result, f"CFI_{length}", "volume", close.index, offset, kwargs
    )


def evmacd(
    close: Series, volume: Series, fast: Int = None, slow: Int = None,
    signal: Int = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Elastic Volume MACD

    The difference of a fast and a slow elastic volume weighted average, with
    its signal line. It is read like the MACD, but bars with a high volume
    move it more.

    Sources:
        * Christian P. Fries, "Elastic Volume Weighted Moving Average", 2001

    See Also:
        ```evwma```, ```vwmacd```

    Parameters:
        close (pd.Series): ```close``` Series
        volume (pd.Series): ```volume``` Series
        fast (int): The fast period. Default: ```20```
        slow (int): The slow period. Default: ```40```
        signal (int): The signal period. Default: ```9```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns: line, histogram, signal line
    """
    # Validate
    fast = int(v_lowerbound(fast, 1, 20, strict=False))
    slow = int(v_lowerbound(slow, 1, 40, strict=False))
    signal = int(v_lowerbound(signal, 1, 9, strict=False))
    if fast > slow:
        fast, slow = slow, fast
    arrays = v_arrays(slow + signal, close, volume)
    if arrays is None:
        return

    # Calculate
    line = _elastic_difference(*arrays, fast, slow)
    if line is None:
        return
    average = ema(line, signal)

    # Offset, Fill, Name and Category
    _props = f"_{fast}_{slow}_{signal}"
    data = {
        f"EVMACD{_props}": line,
        f"EVMACDh{_props}": line - average,
        f"EVMACDs{_props}": average
    }
    return finish(
        data, f"EVMACD{_props}", "volume", close.index, offset, kwargs
    )


def _elastic_difference(close, volume, fast, slow):
    """The fast minus the slow evwma, or None without enough data."""
    from pandas_ta.overlap import evwma

    close, volume = Series(close), Series(volume)
    quick = evwma(close, volume, fast)
    calm = evwma(close, volume, slow)
    if quick is None or calm is None:
        return None
    line = quick.to_numpy() - calm.to_numpy()
    # Averages of equal prices differ only by rounding errors
    line[np.abs(line) <= 1e-12 * np.abs(calm.to_numpy())] = 0.0
    return line


def evstc(
    close: Series, volume: Series, tc_length: Int = None, fast: Int = None,
    slow: Int = None, factor: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Elastic Volume Schaff Trend Cycle

    The Schaff Trend Cycle of the difference of two elastic volume weighted
    averages. It moves from 0 to 100: a rise from the low values shows the
    start of an up trend, a fall from the high ones that of a down trend.

    Sources:
        * Doug Schaff, the Schaff Trend Cycle
        * Christian P. Fries, "Elastic Volume Weighted Moving Average", 2001

    See Also:
        ```stc```

    Parameters:
        close (pd.Series): ```close``` Series
        volume (pd.Series): ```volume``` Series
        tc_length (int): Period of the cycle. Default: ```10```
        fast (int): The fast period. Default: ```12```
        slow (int): The slow period. Default: ```30```
        factor (float): Smoothing factor, at most 1. Default: ```0.5```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns: trend cycle, difference of the averages,
            stochastic
    """
    # Validate
    tc_length = int(v_lowerbound(tc_length, 1, 10, strict=False))
    fast = int(v_lowerbound(fast, 1, 12, strict=False))
    slow = int(v_lowerbound(slow, 1, 30, strict=False))
    factor = float(v_pos_default(factor, 0.5))
    if factor > 1:  # The cycle would leave the range from 0 to 100
        factor = 0.5
    if fast > slow:
        fast, slow = slow, fast
    arrays = v_arrays(
        max(2 * slow - 1, slow + 2 * tc_length), close, volume
    )
    if arrays is None:
        return
    c, v = arrays

    # Calculate
    from pandas_ta.momentum import stc

    line = _elastic_difference(c, v, fast, slow)
    if line is None or isnan(line).all():
        return
    start = int(np.argmin(isnan(line)))
    cycle = stc(
        Series(c[start:]), tc_length, fast, slow, factor,
        osc=Series(line[start:])
    )
    if cycle is None:
        return
    columns = np.full((3, c.size), nan)
    columns[:, start:] = cycle.to_numpy().T
    columns[:, isnan(line)] = nan  # stc repeats its last value there

    # Offset, Fill, Name and Category
    _props = f"_{tc_length}_{fast}_{slow}_{factor}"
    data = {
        f"EVSTC{_props}": columns[0],
        f"EVSTCmacd{_props}": columns[1],
        f"EVSTCstoch{_props}": columns[2]
    }
    return finish(
        data, f"EVSTC{_props}", "volume", close.index, offset, kwargs
    )


def fve(
    high: Series, low: Series, close: Series, volume: Series,
    length: Int = None, factor: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Finite Volume Element

    The share of the volume, from -100 to 100, that came with a clear move up
    less the one with a clear move down. What is a clear move depends on the
    volatility. Positive values show accumulation, negative ones distribution.

    Sources:
        * Markos Katsanos, Stocks & Commodities, April and September 2003

    See Also:
        ```vfi```

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        volume (pd.Series): ```volume``` Series
        length (int): The period. Default: ```22```
        factor (float): Volatility of a clear move. Default: ```0.1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = int(v_lowerbound(length, 1, 22, strict=False))
    factor = float(v_pos_default(factor, 0.1))
    arrays = v_arrays(2 * length, high, low, close, volume)
    if arrays is None:
        return
    h, l, c, v = arrays

    # Calculate
    typical = (h + l + c) / 3
    log_typical = _log(typical)
    inside = _log(h) - _log(l)
    between = log_typical - shift(log_typical)
    threshold = c * factor * (
        deviation(inside, length) + deviation(between, length)
    )
    move = c - (h + l) / 2 + typical - shift(typical)
    # A missing threshold or move makes the sign missing
    sign = np.where(isnan(threshold + move), nan, 0.0)
    sign[move > threshold] = 1.0
    sign[move < -threshold] = -1.0
    counted = np.where(isnan(sign), nan, v)
    result = 100 * divide(total(sign * v, length), total(counted, length))

    # Offset, Fill, Name and Category
    return finish(
        result, f"FVE_{length}_{factor}", "volume", high.index, offset, kwargs
    )


def _log(x):
    """The logarithm, missing where x is not positive."""
    return np.log(np.where(x > 0, x, nan))


def pressure(
    high: Series, low: Series, close: Series, volume: Series,
    length: Int = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Pressure

    The difference of the buying and the selling pressure of a bar, compared
    with the usual range and volume. It is positive if the close is in the
    upper half of the bar. The running sum shows who leads over a longer time.

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        volume (pd.Series): ```volume``` Series
        length (int): The period. Default: ```14```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: pressure, sum of the pressure so far
    """
    # Validate
    length = int(v_lowerbound(length, 1, 14, strict=False))
    arrays = v_arrays(length, high, low, close, volume)
    if arrays is None:
        return
    h, l, c, v = arrays

    # Calculate
    balance = divide((c - l) - (h - c), wilder_atr(h, l, c, length))
    result = balance * divide(v, sma(v, length))

    # Offset, Fill, Name and Category
    data = {
        f"PRESSURE_{length}": result,
        f"PRESSUREc_{length}": accumulate(result)
    }
    return finish(
        data, f"PRESSURE_{length}", "volume", high.index, offset, kwargs
    )


def vpci(
    close: Series, volume: Series, fast: Int = None, slow: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Volume Price Confirmation Indicator

    Compares volume weighted averages with simple ones. A positive value shows
    that the volume confirms the trend of the price, a negative value that it
    contradicts the trend.

    Sources:
        * Buff Dormeier, "Between Price and Volume", Stocks & Commodities,
          2007

    Parameters:
        close (pd.Series): ```close``` Series
        volume (pd.Series): ```volume``` Series
        fast (int): The fast period. Default: ```5```
        slow (int): The slow period. Default: ```20```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns: line, histogram, signal line
    """
    # Validate
    fast = int(v_lowerbound(fast, 1, 5, strict=False))
    slow = int(v_lowerbound(slow, 1, 20, strict=False))
    if fast > slow:
        fast, slow = slow, fast
    arrays = v_arrays(slow, close, volume)
    if arrays is None:
        return
    c, v = arrays

    # Calculate
    confirmation = _volume_mean(c, v, slow) - sma(c, slow)
    ratio = divide(_volume_mean(c, v, fast), sma(c, fast))
    multiplier = divide(sma(v, fast), sma(v, slow))
    line = confirmation * ratio * multiplier
    average = _volume_mean(line, v, fast)

    # Offset, Fill, Name and Category
    _props = f"_{fast}_{slow}"
    data = {
        f"VPCI{_props}": line,
        f"VPCIh{_props}": line - average,
        f"VPCIs{_props}": average
    }
    return finish(
        data, f"VPCI{_props}", "volume", close.index, offset, kwargs
    )


def _volume_mean(x, volume, length):
    """The mean of each window of x, weighted by the volume."""
    return divide(total(x * volume, length), total(volume, length))


def wobv(
    close: Series, volume: Series, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Weighted On-Balance Volume

    The running sum of the volume multiplied by the change of the price. Other
    than in the On-Balance Volume, a large change counts more than a small one.

    See Also:
        ```obv```, ```pvt```

    Parameters:
        close (pd.Series): ```close``` Series
        volume (pd.Series): ```volume``` Series
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    arrays = v_arrays(2, close, volume)
    if arrays is None:
        return
    c, v = arrays

    # Calculate
    result = accumulate(v * (c - shift(c)))

    # Offset, Fill, Name and Category
    return finish(result, "WOBV", "volume", close.index, offset, kwargs)
