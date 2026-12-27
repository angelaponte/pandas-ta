# -*- coding: utf-8 -*-
from pandas import DataFrame, Series

from pandas_ta._typing import DictLike, Int
from pandas_ta.ma import ma
from pandas_ta.trend.long_run import long_run
from pandas_ta.trend.short_run import short_run
from pandas_ta.utils import v_mamode, v_offset, v_pos_default, v_series
from pandas_ta.utils._result import finish

from .obv import obv


def aobv(
    close: Series,
    volume: Series,
    fast: Int = None,
    slow: Int = None,
    max_lookback: Int = None,
    min_lookback: Int = None,
    mamode: str = None,
    run_length: Int = None,
    offset: Int = None,
    **kwargs: DictLike
) -> DataFrame:
    """Archer On Balance Volume

    This indicator, by Kevin Johnson, attempts to identify OBV trends using
    two moving averages. It also attempts to identify if the moving averages
    are in a long_run or short_run. Finally, it also calculates the rolling
    maximum and minimum of OBV.

    Sources:
        * Kevin Johnson

    Parameters:
        close (pd.Series): ```close``` Series
        volume (pd.Series): ```volume``` Series
        fast (int): Fast MA period. Default: ```4```
        slow (int): Slow MA period. Default: ```12```
        max_lookback (int): Maximum OBV period. Default: ```2```
        min_lookback (int): Minimum OBV period. Default: ```2```
        run_length (int): Long and short run period. Default: ```2```
        mamode (str): See ```help(ta.ma)```. Default: ```"ema"```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 7 columns

    Note:
        * See ```help(ta.long_run)```
        * See ```help(ta.short_run)```
    """
    fast, slow = sorted((v_pos_default(fast, 4), v_pos_default(slow, 12)))
    max_lookback = v_pos_default(max_lookback, 2)
    min_lookback = v_pos_default(min_lookback, 2)
    run_length = v_pos_default(run_length, 2)
    mamode = v_mamode(mamode, "ema")

    # After sorting, slow is the larger period
    needed = max(max_lookback, min_lookback) + slow
    close = v_series(close, needed)
    volume = v_series(volume, needed)
    if close is None or volume is None:
        return None

    options = {
        key: value for key, value in kwargs.items()
        if key not in ("fillna", "length")
    }
    balance = obv(close=close, volume=volume, **options)
    if balance is None:
        return None

    fast_average = ma(mamode, balance, length=fast, **options)
    slow_average = ma(mamode, balance, length=slow, **options)
    if fast_average is None or slow_average is None:
        return None

    longs = long_run(fast_average, slow_average, length=run_length)
    shorts = short_run(fast_average, slow_average, length=run_length)
    if longs is None or shorts is None:
        return None

    letter = mamode[0].lower()
    columns = {
        balance.name: balance,
        f"OBV_min_{min_lookback}": balance.rolling(min_lookback).min(),
        f"OBV_max_{max_lookback}": balance.rolling(max_lookback).max(),
        f"OBV{letter}_{fast}": fast_average,
        f"OBV{letter}_{slow}": slow_average,
        f"AOBV_LR_{run_length}": longs,
        f"AOBV_SR_{run_length}": shorts,
    }
    name = (
        f"AOBV{letter}_{fast}_{slow}"
        f"_{min_lookback}_{max_lookback}_{run_length}"
    )
    return finish(
        columns, name, "volume", close.index, v_offset(offset), kwargs
    )
