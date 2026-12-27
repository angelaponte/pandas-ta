# -*- coding: utf-8 -*-
from numpy import full, nan
from pandas import DataFrame, Series, concat
from pandas_ta._typing import DictLike, Int
from pandas_ta.maps import Imports
from pandas_ta.overlap import ema
from pandas_ta.utils import (
    signals,
    v_offset,
    v_pos_default,
    v_series,
    v_talib
)
from pandas_ta.utils._result import finish


def _signal_line(line: Series, length: Int, talib: bool) -> Series | None:
    """EMA of a line, which starts at the first valid bar of the line."""
    # By position, so that an index with duplicates works as well.
    start = int(line.notna().to_numpy().argmax())
    average = ema(line.iloc[start:], length=length, talib=talib)
    if average is None:
        return None
    values = full(line.size, nan)
    values[start:] = average.to_numpy()
    return Series(values, index=line.index)


def _signal_columns(df: DataFrame, offset: Int, options: DictLike) -> list:
    """The signals of the histogram, then those of the MACD.

    The columns of df must not be shifted yet: offset applies to the signals.
    """
    shared = {
        "xa": options.get("xa", 0),
        "xb": options.get("xb"),
        "xseries": options.get("xseries"),
        "xseries_a": options.get("xseries_a"),
        "xseries_b": options.get("xseries_b"),
        "cross_series": options.get("cross_series", True),
        "offset": offset,
    }
    chosen = options.get("cross_values")
    line, histogram = df.columns[0], df.columns[1]
    return [
        signals(
            indicator=df[column],
            cross_values=chosen if isinstance(chosen, bool) else default,
            **shared
        )
        for column, default in ((histogram, True), (line, False))
    ]


def macd(
    close: Series,
    fast: Int = None,
    slow: Int = None,
    signal: Int = None,
    talib: bool = None,
    offset: Int = None,
    **kwargs: DictLike
) -> DataFrame:
    """Moving Average Convergence Divergence

    This indicator attempts to identify trends.

    Sources:
        * Gerald Appel, "Technical Analysis: Power Tools for Active Investors",
            2005
        * [tradingview](https://www.tradingview.com/wiki/MACD_(Moving_Average_Convergence/Divergence))

    Parameters:
        close (pd.Series): ```close``` Series
        fast (int): Fast MA period. Default: ```12```
        slow (int): Slow MA period. Default: ```26```
        signal (int): Signal period. Default: ```9```
        talib (bool): If installed, use TA Lib. Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        asmode (value): The MACD of the histogram: the histogram takes the
            place of the MACD line, with a signal line and a histogram of
            its own. Default: ```False```
        signal_indicators (value): Add the columns of ```signals()``` for
            the histogram and the MACD. Default: ```False```
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns
    """
    fast, slow = sorted((v_pos_default(fast, 12), v_pos_default(slow, 26)))
    signal = v_pos_default(signal, 9)
    close = v_series(close, slow + signal - 1)
    if close is None:
        return None

    talib = v_talib(talib)
    offset = v_offset(offset)
    asmode = kwargs.get("asmode", False)

    if talib and Imports["talib"]:
        from talib import MACD
        line, smoothed, histogram = MACD(close, fast, slow, signal)
    else:
        quick = ema(close, length=fast, talib=talib)
        slack = ema(close, length=slow, talib=talib)
        if quick is None or slack is None:
            return None
        line = quick - slack
        smoothed = _signal_line(line, signal, talib)
        if smoothed is None:
            return None
        histogram = line - smoothed

    if asmode:
        line = histogram
        smoothed = _signal_line(line, signal, talib)
        if smoothed is None:
            return None
        histogram = line - smoothed

    prefix = "MACDAS" if asmode else "MACD"
    periods = f"_{fast}_{slow}_{signal}"
    data = {
        f"{prefix}{periods}": line,
        f"{prefix}h{periods}": histogram,
        f"{prefix}s{periods}": smoothed,
    }
    name = f"{prefix}{periods}"
    df = finish(data, name, "momentum", close.index, offset, kwargs)

    if kwargs.get("signal_indicators", False):
        # signals() shifts its own result, so it needs the bars before a shift.
        unshifted = finish(data, name, "momentum", close.index, 0, kwargs)
        extra = _signal_columns(unshifted, offset, kwargs)
        return concat([df, *extra], axis=1)
    return df
