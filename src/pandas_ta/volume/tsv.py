# -*- coding: utf-8 -*-
from sys import float_info

from pandas import DataFrame, Series

from pandas_ta._typing import DictLike, Int
from pandas_ta.ma import ma
from pandas_ta.utils import (
    v_drift, v_mamode, v_offset, v_pos_default, v_series
)
from pandas_ta.utils._result import finish


def tsv(
    close: Series,
    volume: Series,
    length: Int = None,
    signal: Int = None,
    mamode: str = None,
    drift: Int = None,
    offset: Int = None,
    **kwargs: DictLike
) -> DataFrame:
    """Time Segmented Volume

    This indicator, by Worden Brothers Inc., attempts to quantify the amount
    of money flowing at various time segments of price and time; similar to
    On Balance Volume.

    Sources:
        * Worden Brothers, Inc.
        * [tc2000](https://help.tc2000.com/m/69404/l/747088-time-segmented-volume)

    Parameters:
        close (pd.Series): ```close``` Series
        volume (pd.Series): ```volume``` Series
        length (int): The period. Default: ```18```
        signal (int): Signal period. Default: ```10```
        mamode (str): See ```help(ta.ma)```. Default: ```"sma"```
        drift (int): Difference amount. Default: ```1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns

    Note:
        * The zero line is called the baseline.
        * Entries and exits signals occur when crossing the baseline.
    """
    length = v_pos_default(length, 18)
    signal = v_pos_default(signal, 10)
    mamode = v_mamode(mamode, "sma")
    drift = v_drift(drift)
    close = v_series(close, max(length, signal) + 1)
    volume = v_series(volume)
    if close is None or volume is None:
        return None

    size = volume.abs()
    size = size.mask(size < float_info.epsilon, 0.0)
    change = close.diff(drift)
    previous = close.shift(1)

    # Bar 0 has no previous close, there only the change decides
    unknown = previous.isna()
    unknown.iloc[0] = False
    unknown |= change.isna() | size.isna()

    flow = (size * change).mask(close == previous, 0.0).mask(unknown)
    total = flow.rolling(length).sum()
    if total.isna().all():
        return None

    average = ma(mamode, total, length=signal)
    if average is None:
        return None

    suffix = f"_{length}_{signal}"
    columns = {
        f"TSV{suffix}": total,
        f"TSVs{suffix}": average,
        f"TSVr{suffix}": total / average,
    }
    return finish(
        columns, f"TSV{suffix}", "volume", close.index,
        v_offset(offset), kwargs
    )
