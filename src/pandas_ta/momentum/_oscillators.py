# -*- coding: utf-8 -*-
# Adapted from Wickra (MIT License), rewritten in Python with changes. See
# THIRD_PARTY_LICENSES.
"""Oscillators from the R community"""
from numba import njit
from numpy import clip, exp, fabs, floor, full, isnan, log, nan, where
from pandas import DataFrame, Series
from pandas_ta._typing import Array, DictLike, Int
from pandas_ta.utils import v_anchor, v_lowerbound, v_pos_default
from pandas_ta.utils._arrays import (
    deviation,
    divide,
    ema,
    groups,
    highest,
    linear,
    lowest,
    shift,
    sma,
    v_arrays,
    wilder_rsi
)
from pandas_ta.utils._result import finish
from pandas_ta.utils._windows import nb_rolling_mad

__all__ = [
    "acci",
    "aoh",
    "arsi",
    "dymi",
    "fisher_rsi",
    "impulse",
    "kase_ps",
    "rmi",
    "rsi_anchored",
    "stoch_cci",
    "tsfosc",
    "wave_pm",
    "zlmacd",
]


def acci(
    high: Series, low: Series, close: Series, length: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Adaptive CCI

    The Commodity Channel Index with an average that follows the price faster
    if it has a trend. Its speed is that of the ```kama```.

    Sources:
        * Perry J. Kaufman, "Trading Systems and Methods"

    See Also:
        ```cci```

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_lowerbound(length, 1, 20)
    data = v_arrays(length, high, low, close)
    if data is None:
        return

    # Calculate
    h, l, c = data
    typical = (h + l + c) / 3

    # Offset, Fill, Name and Category
    return finish(
        nb_acci(typical, length), f"ACCI_{length}", "momentum", high.index,
        offset, kwargs
    )


@njit(cache=True)
def nb_efficiency(x, start, end):
    """Kaufman's constant for the bars from start to end: the square of a
    weight between those of an EMA with 2 and with 30 bars"""
    path = 0.0
    for j in range(start + 1, end + 1):
        path += abs(x[j] - x[j - 1])
    ratio = min(abs(x[end] - x[start]) / path, 1.0) if path > 0 else 0.0
    return (ratio * (2 / 3 - 2 / 31) + 2 / 31) ** 2


@njit(cache=True)
def nb_acci(x, n):
    m, average = x.size, nan
    result = full(m, nan)
    for i in range(n - 1, m):
        window = x[i - n + 1:i + 1]
        if isnan(window).any():
            continue
        if isnan(average):
            average = window.mean()
        else:
            average += nb_efficiency(x, i - n + 1, i) * (x[i] - average)
        deviation = fabs(window - average).mean()
        result[i] = 0.0
        if deviation > 0:
            result[i] = (x[i] - average) / (0.015 * deviation)
    return result


def arsi(
    close: Series, length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Adaptive RSI

    The Relative Strength Index with averages that are faster if the price has
    a trend. Their speed is that of the ```kama```.

    Sources:
        * Perry J. Kaufman, "Trading Systems and Methods"

    See Also:
        ```rsi```

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```14```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 14)
    data = v_arrays(length+1, close)
    if data is None:
        return

    # Calculate
    c = data[0]

    # Offset, Fill, Name and Category
    return finish(
        nb_arsi(c, length), f"ARSI_{length}", "momentum", close.index, offset,
        kwargs
    )


@njit(cache=True)
def nb_arsi(x, n):
    m, gain, loss = x.size, nan, nan
    result = full(m, nan)
    for i in range(n, m):
        window = x[i - n:i + 1]
        if isnan(window).any():
            continue
        if isnan(gain):
            gain = loss = 0.0
            for j in range(1, n + 1):
                gain += max(window[j] - window[j - 1], 0.0) / n
                loss += max(window[j - 1] - window[j], 0.0) / n
        else:
            speed = nb_efficiency(x, i - n, i)
            gain += speed * (max(x[i] - x[i - 1], 0.0) - gain)
            loss += speed * (max(x[i - 1] - x[i], 0.0) - loss)
        result[i] = 100 * gain / (gain + loss) if gain + loss > 0 else 50.0
    return result


def rsi_anchored(
    close: Series, anchor: str = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Anchored RSI

    The Relative Strength Index with all the changes since a bar instead of a
    number of bars: the sum of the rises divided by the sum of all the changes.

    See Also:
        ```rsi```

    Parameters:
        close (pd.Series): ```close``` Series
        anchor (str): Start again every day "D", week "W", month "M", ..., if
            the index has dates. By default, it starts at the first bar.
            Default: ```""```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    anchor = v_anchor(anchor, "")
    data = v_arrays(2, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    change = c - shift(c)
    data = nb_anchored_sums(groups(close.index, anchor), change)
    result = 100 * divide(data[0], data[0] + data[1], 0.5)

    # Offset, Fill, Name and Category
    return finish(
        result, f"RSIA{anchor and f'_{anchor}'}", "momentum", close.index,
        offset, kwargs
    )


@njit(cache=True)
def nb_anchored_sums(group, change):
    """Sum of the rises and of the falls since the start of the group"""
    result = full((2, change.size), nan)
    rise = fall = 0.0
    for i in range(change.size):
        if i == 0 or group[i] != group[i - 1]:
            rise = fall = 0.0  # The first bar has no change
        elif not isnan(change[i]):
            rise += max(change[i], 0.0)
            fall += max(-change[i], 0.0)
            result[0, i], result[1, i] = rise, fall
    return result


def dymi(
    close: Series, length: Int = None, std_length: Int = None,
    ma_length: Int = None, min_length: Int = None, max_length: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Dynamic Momentum Index

    Tushar Chande and Stanley Kroll's RSI with less bars while the volatility
    is above its average, and more bars while it is below.

    Sources:
        * Tushar S. Chande and Stanley Kroll, "The New Technical Trader",
          1994

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Bars of the RSI if the volatility is equal to its
            average. Default: ```14```
        std_length (int): Bars of the standard deviation. Default: ```5```
        ma_length (int): Bars of the average of the deviation. Default:
            ```10```
        min_length (int): Least bars of the RSI. Default: ```5```
        max_length (int): Most bars of the RSI. Default: ```30```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 14)
    std_length = v_lowerbound(std_length, 1, 5)
    ma_length = v_pos_default(ma_length, 10)
    min_length = v_pos_default(min_length, 5)
    max_length = v_pos_default(max_length, 30)
    data = v_arrays(max(max_length,std_length+ma_length)+1, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    max_length = max(min_length, max_length)
    volatility = deviation(c, std_length)
    ratio = divide(volatility, sma(volatility, ma_length), 0)
    bars = divide(full(c.size, float(length)), ratio, max_length)
    bars = clip(floor(bars + 0.5), min_length, max_length)

    # Offset, Fill, Name and Category
    return finish(
        nb_dymi(c - shift(c), bars, max_length), f"DYMI_{length}", "momentum",
        close.index, offset, kwargs
    )


@njit(cache=True)
def nb_dymi(change, bars, longest):
    result = full(change.size, nan)
    for i in range(longest, change.size):
        if isnan(bars[i]):
            continue
        rise = fall = 0.0
        for j in range(i - int(bars[i]) + 1, i + 1):
            rise += max(change[j], 0.0) if not isnan(change[j]) else nan
            fall += max(-change[j], 0.0)
        if not isnan(rise):
            result[i] = 100 * rise / (rise + fall) if rise + fall > 0 else 50.0
    return result


def fisher_rsi(
    close: Series, length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Fisher RSI

    John Ehlers's Fisher Transform of the Relative Strength Index, so that its
    turning points are clearer.

    Sources:
        * John F. Ehlers, "Cybernetic Analysis for Stocks and Futures",
          2004

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```14```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 14)
    data = v_arrays(length+1, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    x = clip(wilder_rsi(c - shift(c), length) / 50 - 1, -0.999, 0.999)

    # Offset, Fill, Name and Category
    return finish(
        0.5 * log((1 + x) / (1 - x)), f"FRSI_{length}", "momentum",
        close.index, offset, kwargs
    )


def rmi(
    close: Series, length: Int = None, mom_length: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Relative Momentum Index

    Roger Altman's RSI with the changes over several bars instead of one.

    Sources:
        * Roger Altman, "Relative Momentum Index: Modifying RSI", Technical
          Analysis of Stocks & Commodities, February 1993

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```14```
        mom_length (int): Bars of each change. Default: ```5```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 14)
    mom_length = v_pos_default(mom_length, 5)
    data = v_arrays(length+mom_length, close)
    if data is None:
        return

    # Calculate
    c = data[0]

    # Offset, Fill, Name and Category
    return finish(
        wilder_rsi(c - shift(c, mom_length), length), f"RMI_{length}_{mom_length}",
        "momentum", close.index, offset, kwargs
    )


def stoch_cci(
    high: Series, low: Series, close: Series, length: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Stochastic CCI

    The position of the Commodity Channel Index between its own lowest and
    highest value of the period, from 0 to 100.

    See Also:
        ```cci```

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```14```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_lowerbound(length, 1, 14)
    data = v_arrays(2*length-1, high, low, close)
    if data is None:
        return

    # Calculate
    h, l, c = data
    typical = (h + l + c) / 3
    mad = nb_rolling_mad(typical, length, length)
    cci = divide(typical - sma(typical, length), 0.015 * mad, 0)
    bottom = lowest(cci, length)

    # Offset, Fill, Name and Category
    return finish(
        100 * divide(cci - bottom, highest(cci, length) - bottom, 0.5),
        f"STCCI_{length}", "momentum", high.index, offset, kwargs
    )


def aoh(
    high: Series, low: Series, fast: Int = None, slow: Int = None,
    lookback: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Awesome Oscillator Histogram

    The change of Bill Williams's Awesome Oscillator.

    See Also:
        ```ao```

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        fast (int): Bars of the fast average. Default: ```5```
        slow (int): Bars of the slow average. Default: ```34```
        lookback (int): Bars of the change. Default: ```1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    fast = v_pos_default(fast, 5)
    slow = v_pos_default(slow, 34)
    lookback = v_pos_default(lookback, 1)
    data = v_arrays(max(fast,slow)+lookback, high, low)
    if data is None:
        return

    # Calculate
    h, l = data
    middle = (h + l) / 2
    ao = sma(middle, fast) - sma(middle, slow)

    # Offset, Fill, Name and Category
    return finish(
        ao - shift(ao, lookback), f"AOH_{fast}_{slow}_{lookback}", "momentum",
        high.index, offset, kwargs
    )


def impulse(
    close: Series, length: Int = None, fast: Int = None, slow: Int = None,
    signal: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Elder's Impulse System

    Alexander Elder's system: 1 if both the EMA and the MACD histogram rise, -1
    if both fall, and otherwise 0.

    Sources:
        * Alexander Elder, "Come Into My Trading Room", 2002

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Bars of the EMA. Default: ```13```
        fast (int): Fast bars of the MACD. Default: ```12```
        slow (int): Slow bars of the MACD. Default: ```26```
        signal (int): Signal bars of the MACD. Default: ```9```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 13)
    fast = v_pos_default(fast, 12)
    slow = v_pos_default(slow, 26)
    signal = v_pos_default(signal, 9)
    data = v_arrays(max(length,max(fast,slow)+signal), close)
    if data is None:
        return

    # Calculate
    c = data[0]
    trend = ema(c, length)
    macd = ema(c, fast) - ema(c, slow)
    histogram = macd - ema(macd, signal)
    rise, change = trend - shift(trend), histogram - shift(histogram)
    result = 1.0 * ((rise > 0) & (change > 0)) - 1.0 * ((rise < 0) & (change < 0))
    result = where(isnan(rise + change), nan, result)

    # Offset, Fill, Name and Category
    return finish(
        result, f"IMPULSE_{length}_{fast}_{slow}_{signal}", "momentum",
        close.index, offset, kwargs
    )


def tsfosc(
    close: Series, length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Time Series Forecast Oscillator

    The difference in percent between the ```close``` and the forecast for the
    next bar of the line of least squares. The ```fosc``` uses the forecast of
    the previous bar.

    See Also:
        ```fosc``` and ```tsf```

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```14```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_lowerbound(length, 1, 14)
    data = v_arrays(length, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    slope, last = linear(c, length)

    # Offset, Fill, Name and Category
    return finish(
        100 * divide(c - last - slope, c), f"TSFOSC_{length}", "momentum",
        close.index, offset, kwargs
    )


def zlmacd(
    close: Series, fast: Int = None, slow: Int = None, signal: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Zero Lag MACD

    The MACD with John Ehlers and Ric Way's zero lag averages, for its lines
    and the signal.

    Sources:
        * John F. Ehlers and Ric Way, "Zero Lag (Well, Almost)", 2010

    See Also:
        ```macd``` and ```zlma```

    Parameters:
        close (pd.Series): ```close``` Series
        fast (int): Bars of the fast average. Default: ```12```
        slow (int): Bars of the slow average. Default: ```26```
        signal (int): Bars of the signal. Default: ```9```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns: line, histogram and signal
    """
    # Validate
    fast = v_pos_default(fast, 12)
    slow = v_pos_default(slow, 26)
    signal = v_pos_default(signal, 9)
    data = v_arrays(max(fast,slow)+signal, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    line = _zlema(c, fast) - _zlema(c, slow)
    line_signal = _zlema(line, signal)
    _props = f"_{fast}_{slow}_{signal}"

    # Offset, Fill, Name and Category
    data = {
        f"ZLMACD{_props}": line,
        f"ZLMACDh{_props}": line - line_signal,
        f"ZLMACDs{_props}": line_signal
    }
    return finish(data, f"ZLMACD{_props}", "momentum", close.index, offset, kwargs)


def _zlema(x: Array, n: Int) -> Array:
    return ema(2 * x - shift(x, (n - 1) // 2), n)


def kase_ps(
    high: Series, low: Series, close: Series, length: Int = None,
    smooth: Int = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Kase Permission Stochastic

    Cynthia Kase's stochastic with two smoothed lines: it permits long trades
    while the fast one is above the slow one, and short ones if it is below.

    Sources:
        * Cynthia A. Kase, "Trading with the Odds", 1996

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): Bars of the stochastic. Default: ```9```
        smooth (int): Bars of the average of each line. Default: ```3```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: fast and slow line
    """
    # Validate
    length = v_pos_default(length, 9)
    smooth = v_pos_default(smooth, 3)
    data = v_arrays(length+2*smooth, high, low, close)
    if data is None:
        return

    # Calculate
    h, l, c = data
    bottom = lowest(l, length)
    k = 100 * divide(c - bottom, highest(h, length) - bottom, 0.5)
    line = ema(k, smooth)
    _props = f"_{length}_{smooth}"

    # Offset, Fill, Name and Category
    data = {
        f"KPSf{_props}": line,
        f"KPSs{_props}": ema(line, smooth)
    }
    return finish(data, f"KPS{_props}", "momentum", high.index, offset, kwargs)


def wave_pm(
    close: Series, length: Int = None, smooth: Int = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Wave PM

    Cynthia Kase's peak momentum statistic: it is near 100 if the change of the
    price over the period is large compared with the past changes.

    Sources:
        * Cynthia A. Kase, "Trading with the Odds", 1996

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Bars of each change and of the average of its square.
            Default: ```20```
        smooth (int): Bars of the average of the result. Default: ```5```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 20)
    smooth = v_pos_default(smooth, 5)
    data = v_arrays(2*length+smooth, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    square = (c - shift(c, length)) ** 2
    result = 1 - exp(-divide(square, 2 * ema(square, length), 0))

    # Offset, Fill, Name and Category
    return finish(
        100 * ema(result, smooth), f"WAVEPM_{length}_{smooth}", "momentum",
        close.index, offset, kwargs
    )
