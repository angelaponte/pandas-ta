# -*- coding: utf-8 -*-
from numba import njit
from numpy import arange, concatenate, empty, maximum, nan, where
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.ma import ma
from pandas_ta.utils import (
    v_bool,
    v_drift,
    v_lowerbound,
    v_mamode,
    v_offset,
    v_scalar,
    v_series
)
from pandas_ta.utils._result import finish
from .rsi import rsi


@njit(cache=True)
def _rising_stop(value, level):
    stop = empty(value.size)
    stop[0] = 0.0
    for t in range(1, value.size):
        last = stop[t - 1]
        stop[t] = level[t]
        # False if the level is missing, which then remains the result.
        if value[t - 1] > last and value[t] > last and last > level[t]:
            stop[t] = last
    return stop


def _crosses(value, stop):
    """Where value changes sides of the stop of the bar before."""
    before = concatenate(([nan], value[:-1]))
    stop1 = concatenate(([0.0], stop[:-1]))
    stop2 = concatenate(([0.0], stop1[:-1]))
    up = (value > stop1) & (before < stop2)
    down = (value <= stop1) & (before >= stop2)
    return up | down


def qqe(
    close: Series, length: Int = None, smooth: Int = None,
    factor: IntFloat = None, mamode: str = None,
    drift: Int = None, offset: Int = None, *, bands: bool = None,
    **kwargs: DictLike
) -> DataFrame:
    """Quantitative Qualitative Estimation

    This indicator is similar to SuperTrend but uses a Smoothed ```rsi```
    with upper and lower bands.

    Sources:
        * [prorealcode](https://www.prorealcode.com/prorealtime-indicators/qqe-quantitative-qualitative-estimation/)
        * [tradingpedia](https://www.tradingpedia.com/forex-trading-indicators/quantitative-qualitative-estimation)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): RSI period. Default: ```14```
        smooth (int): RSI smoothing period. Default: ```5```
        factor (float): QQE Factor. Default: ```4.236```
        mamode (str): See ```help(ta.ma)```. Default: ```"ema"```
        bands (bool): Include both bands and the trend.
            Default: ```False```
        drift (int): Difference amount. Default: ```1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 4 columns, or 7 with the bands

    Tip: Trend
        * Long: When the Smoothed RSI crosses the previous upperband.
        * Short: When the Smoothed RSI crosses the previous lowerband.

    Note:
        By Roman Ignatov (2006).
    """
    length = int(v_lowerbound(length, 1, 14, strict=False))
    smooth = int(v_lowerbound(smooth, 1, 5, strict=False))
    width_length = 2 * length - 1
    close = v_series(close, width_length + smooth)
    if close is None:
        return None

    factor = v_scalar(factor, 4.236)
    mamode = v_mamode(mamode, "ema")
    drift = v_drift(drift)
    offset = v_offset(offset)
    bands = v_bool(bands, False)

    strength = rsi(close, length)
    if strength is None:
        return None
    smoothed = ma(mamode, strength, length=smooth)
    if smoothed is None or smoothed.isna().all():
        return None

    width = (smoothed - smoothed.shift(drift)).abs()
    if width.isna().all():
        return None
    for _ in range(2):
        width = ma("ema", width, length=width_length)
        if width is None or width.isna().all():
            return None

    value = smoothed.to_numpy(dtype=float)
    width = factor * width.to_numpy(dtype=float)
    long_stop = _rising_stop(value, value - width)
    # A falling stop is a rising one upside down. "0.0 -" avoids a -0.0.
    short_stop = 0.0 - _rising_stop(-value, -(value + width))

    # 1 and -1 where the trend is set, 0 where the last one continues.
    trend = where(
        _crosses(value, short_stop), 1,
        where(_crosses(value, long_stop), -1, 0)
    ).astype("int64")
    trend[0] = 1
    trend = trend[maximum.accumulate(where(trend != 0, arange(trend.size), 0))]

    is_long = trend == 1
    line = where(is_long, long_stop, short_stop)
    long = where(is_long, line, nan)
    short = where(is_long, nan, line)
    line[0], long[0], short[0] = value[0], nan, nan

    initial = "" if mamode == "ema" else mamode[0].lower()
    params = f"{initial}_{length}_{smooth}_{factor}"
    name = f"QQE{params}"
    data = {
        name: line,
        f"{name}_RSI{initial.upper()}MA": smoothed,
        f"QQEl{params}": long,
        f"QQEs{params}": short
    }
    if bands:
        data[f"QQEb_l{params}"] = long_stop
        data[f"QQEb_s{params}"] = short_stop
        data[f"QQEd{params}"] = trend
    return finish(data, name, "momentum", close.index, offset, kwargs)
