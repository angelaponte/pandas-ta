# -*- coding: utf-8 -*-

from pandas import DataFrame, Series

from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.ma import ma
from pandas_ta.utils import (
    v_bool,
    v_mamode,
    v_offset,
    v_pos_default,
    v_scalar,
    v_series,
    v_talib,
)
from pandas_ta.utils._result import finish


def smc(
    open_: Series,
    high: Series,
    low: Series,
    close: Series,
    abr_length: Int = None,
    close_length: Int = None,
    vol_length: Int = None,
    percent: Int = None,
    vol_ratio: IntFloat = None,
    asint: bool = None,
    mamode: str = None,
    talib: bool = None,
    offset: Int = None,
    **kwargs: DictLike
) -> DataFrame:
    """Smart Money Concept

    This indicator combines several techniques in an attempt to identify
    significant movements that might indicate "smart money" actions.
    It uses the volatility of the bars and the gaps between them.

    Sources:
        * The fair value gap (imbalance) of the Inner Circle Trader (ICT) method

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        abr_length (int): ABR length. Default: ```14```
        close_length (int): Only a minimum number of bars, and part of the
            names. Default: ```50```
        vol_length (int): Volatility period. Default: ```20```
        percent (int): Only part of the names of the columns.
            Default: ```5```
        vol_ratio (float): Volatility ratio (high) limit. Default: ```1.5```
        asint (bool): Returns as ```Int```. Default: ```True```
        mamode (str): See ```help(ta.ma)```. Default: ```"sma"```
        talib (bool): If installed, use TA Lib. Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 7 columns
    """
    lengths = (
        int(v_pos_default(abr_length, 14)),
        int(v_pos_default(close_length, 50)),
    )
    abr_length, close_length = min(lengths), max(lengths)
    vol_length = int(v_pos_default(vol_length, 20))
    percent = int(v_pos_default(percent, 5))

    # close_length is never the smaller one of the exchanged pair
    minimum = max(close_length, vol_length) + 1
    prices = [v_series(x, minimum) for x in (open_, high, low, close)]
    if any(x is None for x in prices):
        return None
    _, high, low, close = prices

    vol_ratio = v_scalar(vol_ratio, 1.5)
    flag_type = "int64" if v_bool(asint, True) else bool
    mamode = v_mamode(mamode, "sma")
    talib = v_talib(talib)
    offset = v_offset(offset)

    bar_range = high - low
    # Without TA Lib, whose sums are not exactly zero without any range
    usual_range = ma(mamode, bar_range, length=vol_length, talib=False)
    if usual_range is None:
        return None

    top_of_window = high.rolling(abr_length).max()
    window_range = top_of_window - low.rolling(abr_length).min()

    props = f"_{abr_length}_{close_length}_{vol_length}_{percent}"
    unusual = bar_range > vol_ratio * usual_range
    columns = {f"SMChv{props}": unusual.astype(flag_type)}

    gaps = {"b": low - high.shift(2), "t": low.shift(2) - high}
    for side, gap in gaps.items():
        share = 100 * gap / window_range
        counts = (gap > 0) & (share > 1)
        columns[f"SMC{side}f{props}"] = counts.astype(flag_type)
        columns[f"SMC{side}i{props}"] = gap
        columns[f"SMC{side}p{props}"] = share

    return finish(
        columns, f"SMC{props}", "momentum", close.index, offset, kwargs
    )
