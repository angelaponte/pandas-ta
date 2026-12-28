# -*- coding: utf-8 -*-
"""Composite oscillators."""
from numba import njit
from numpy import cos, exp, full, isnan, nan, pi, sin, zeros
from pandas import DataFrame, Series

from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import v_lowerbound, v_offset, v_pos_default
from pandas_ta.utils._arrays import (
    deviation, divide, ema, highest, lowest, shift, sma, v_arrays, wilder_rsi
)
from pandas_ta.utils._pivots import on_valid
from pandas_ta.utils._result import finish

__all__ = ["cycle_rsi", "glrsi", "tke", "traders_dynamic"]


def cycle_rsi(
    close: Series, length: Int = None, fast: Int = None, slow: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Cycle RSI

    The RSI of a price without its trend and its noise: only cycles between
    ```fast``` and ```slow``` bars are left. It turns early in a market that
    moves sideways. The smoother can go a little beyond 0 and 100.

    Sources:
        * John Ehlers, "Cycle Analytics for Traders", 2013, chapter 7

    See Also:
        ```ehlers_stoch```, ```roofing```

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period of the RSI. Default: ```10```
        fast (int): The shortest cycle, at least 2. Default: ```10```
        slow (int): The longest cycle, more than 4 and ```fast```.
            Default: ```48```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = _period(length, 10)
    fast = _period(fast, 10, 2)
    slow = _period(slow, 48, 5)
    if fast >= slow:
        fast, slow = 10, 48
    arrays = v_arrays(length + 10, close)
    if arrays is None:
        return None
    offset = v_offset(offset)

    # Calculate
    result = on_valid(nb_cycle_rsi, *arrays, args=(length, fast, slow))

    # Offset, Fill, Name and Category
    return finish(
        result, f"CRSI_E_{length}_{fast}_{slow}", "momentum", close.index,
        offset, kwargs
    )


def _period(value, default, smallest=1):
    """An integer that is not less than the smallest one allowed."""
    value = int(v_pos_default(value, default))
    return int(v_lowerbound(value, smallest, default, strict=False))


@njit(cache=True)
def nb_super_smoother(x, period):
    """Super smoother of Ehlers. The first two results are the values."""
    a1 = exp(-1.414 * pi / period)
    c2 = 2.0 * a1 * cos(1.414 * pi / period)
    c3 = -a1 * a1
    c1 = 1.0 - c2 - c3
    result = x.copy()
    for t in range(2, x.size):
        result[t] = (
            c1 * (x[t] + x[t - 1]) / 2.0
            + c2 * result[t - 1] + c3 * result[t - 2]
        )
    return result


@njit(cache=True)
def nb_cycle_rsi(close, length, low, high):
    size = close.size
    result = full(size, nan)
    first = length + 2
    if size <= first:
        return result

    w = 0.707 * 2.0 * pi / high
    a = (cos(w) + sin(w) - 1.0) / cos(w)
    gain = (1.0 - a / 2.0) ** 2
    cycle = zeros(size)
    for t in range(2, size):
        cycle[t] = (
            gain * (close[t] - 2.0 * close[t - 1] + close[t - 2])
            + 2.0 * (1.0 - a) * cycle[t - 1]
            - (1.0 - a) ** 2 * cycle[t - 2]
        )
    smooth = nb_super_smoother(cycle, low)

    ratio = zeros(size - first)
    for t in range(first, size):
        # Summed again on each bar: a running sum would keep rounding errors
        up, down = 0.0, 0.0
        for i in range(t - length + 1, t + 1):
            change = smooth[i] - smooth[i - 1]
            if change > 0.0:
                up += change
            else:
                down -= change
        both = up + down
        ratio[t - first] = up / both if both > 0.0 else 0.5
    result[first:] = 100.0 * nb_super_smoother(ratio, low)
    return result


def glrsi(
    close: Series, gamma: IntFloat = None, order: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Generalized Laguerre RSI

    The Laguerre RSI with any number of lines. More lines look further back
    and give a smoother result. It is overbought near 100 and oversold near 0.

    Sources:
        * John Ehlers, "Time Warp - Without Space Travel", 2004

    See Also:
        ```lrsi```

    Parameters:
        close (pd.Series): ```close``` Series
        gamma (float): The damping, between 0 and 1. Default: ```0.5```
        order (int): The number of lines, at least 2. Default: ```8```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    gamma = float(v_pos_default(gamma, 0.5))
    if not gamma < 1.0:
        gamma = 0.5
    order = _period(order, 8, 2)
    arrays = v_arrays(order, close)
    if arrays is None:
        return None
    offset = v_offset(offset)

    # Calculate
    result = on_valid(nb_glrsi, *arrays, args=(gamma, order))

    # Offset, Fill, Name and Category
    return finish(
        result, f"GLRSI_{gamma}_{order}", "momentum", close.index, offset,
        kwargs
    )


@njit(cache=True)
def nb_glrsi(close, gamma, order):
    size = close.size
    result = full(size, nan)
    if size < order:
        return result

    lines = full(order, close[0])
    for t in range(1, size):
        # Written with differences, so that equal prices give equal lines
        before = lines[0]
        lines[0] += (1.0 - gamma) * (close[t] - before)
        for k in range(1, order):
            old = lines[k]
            lines[k] = before + gamma * (old - lines[k - 1])
            before = old
        if t < order - 1:
            continue
        up, down = 0.0, 0.0
        for k in range(order - 1):
            change = lines[k] - lines[k + 1]
            if change > 0.0:
                up += change
            else:
                down -= change
        both = up + down
        result[t] = 100.0 * up / both if both > 0.0 else 50.0
    return result


def tke(
    high: Series, low: Series, close: Series, volume: Series,
    length: Int = None, signal: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """TKE

    The average of seven oscillators: RSI, stochastic, Ultimate Oscillator,
    MFI, Williams %R, momentum and CCI. Buy if it rises above 20, sell if it
    falls below 80.

    Sources:
        * Yasar Erdinc

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        volume (pd.Series): ```volume``` Series
        length (int): The period, at least 2. Default: ```14```
        signal (int): The period of the signal line. Default: ```5```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: the average, signal line
    """
    # Validate
    length = _period(length, 14, 2)
    signal = _period(signal, 5)
    arrays = v_arrays(2 * length + signal, high, low, close, volume)
    if arrays is None:
        return None
    offset = v_offset(offset)

    # Calculate
    from pandas_ta.momentum import cci, rsi, uo
    from pandas_ta.volume import mfi

    h, l, c, v = arrays
    sh, sl, sc, sv = (Series(x, index=close.index) for x in arrays)
    others = [
        rsi(sc, length=length, talib=False),
        uo(
            sh, sl, sc, fast=length // 2, medium=length, slow=2 * length,
            talib=False
        ),
        mfi(sh, sl, sc, sv, length=length, talib=False),
        cci(sh, sl, sc, length=length, talib=False),
    ]
    if any(x is None for x in others):
        return None

    bottom = lowest(l, length)
    stoch = 100.0 * divide(c - bottom, highest(h, length) - bottom)
    total = stoch + (stoch - 100.0) + 100.0 * divide(c, shift(c, length))
    for x in others:
        total = total + x.to_numpy()
    result = total / 7.0
    result[isnan(h) | isnan(l) | isnan(c) | isnan(v)] = nan

    # Offset, Fill, Name and Category
    props = f"_{length}_{signal}"
    data = {f"TKE{props}": result, f"TKEs{props}": ema(result, signal)}
    return finish(
        data, f"TKE{props}", "momentum", close.index, offset, kwargs
    )


def traders_dynamic(
    close: Series, length: Int = None, price: Int = None, signal: Int = None,
    band: Int = None, std: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Traders Dynamic Index

    Two averages of the RSI inside volatility bands of the RSI. The price line
    above the signal line shows strength, the middle band the direction of the
    market, and the distance of the bands its volatility.

    Sources:
        * Dean Malone, "Trading Made Simple", 2008

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period of the RSI. Default: ```13```
        price (int): The period of the price line. Default: ```2```
        signal (int): The period of the signal line. Default: ```7```
        band (int): The period of the bands. Default: ```34```
        std (float): The distance of the bands from the middle, in standard
            deviations. Default: ```1.6185```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 5 columns: lower band, middle band, upper band,
            price line, signal line
    """
    # Validate
    length = _period(length, 13)
    price = _period(price, 2)
    signal = _period(signal, 7)
    band = _period(band, 34)
    std = float(v_pos_default(std, 1.6185))
    arrays = v_arrays(length + band, close)
    if arrays is None:
        return None
    offset = v_offset(offset)

    # Calculate
    c = arrays[0]
    strength = wilder_rsi(c - shift(c), length)
    middle = sma(strength, band)
    distance = std * deviation(strength, band)

    # Offset, Fill, Name and Category
    props = f"_{length}_{price}_{signal}_{band}"
    data = {
        f"TDIl{props}": middle - distance,
        f"TDIm{props}": middle,
        f"TDIu{props}": middle + distance,
        f"TDIp{props}": sma(strength, price),
        f"TDIs{props}": sma(strength, signal),
    }
    return finish(
        data, f"TDI{props}", "momentum", close.index, offset, kwargs
    )
