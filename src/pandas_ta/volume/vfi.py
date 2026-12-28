# -*- coding: utf-8 -*-
from numpy import log, minimum
from pandas import Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.ma import ma
from pandas_ta.overlap import hlc3
from pandas_ta.statistics import stdev
from pandas_ta.utils import (
    v_mamode,
    v_offset,
    v_pos_default,
    v_scalar,
    v_series
)
from pandas_ta.utils._windows import rolling_sum



def vfi(
    high: Series, low: Series, close: Series, volume: Series,
    length: Int = None, coef: IntFloat = None, vcoef: IntFloat = None,
    mamode: str = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Volume Flow Indicator

    Markos Katsanos's improvement of the ```obv```. It ignores small price changes
    and very large volumes. Positive values are bullish.

    Sources:
        * Markos Katsanos, "Volume Flow Indicator", Technical Analysis of Stocks & Commodities, June 2004

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        volume (pd.Series): ```volume``` Series
        length (int): The period. Default: ```130```
        coef (float): Price changes less than this many deviations are
            ignored. Default: ```0.2```
        vcoef (float): Largest volume, as a multiple of it's average.
            Default: ```2.5```
        mamode (str): Average of the result. See ```help(ta.ma)```.
            Default: ```"ema"```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 130)
    _length = max(length, 30) + 3
    high = v_series(high, _length)
    low = v_series(low, _length)
    close = v_series(close, _length)
    volume = v_series(volume, _length)

    if high is None or low is None or close is None or volume is None:
        return

    coef = v_scalar(coef, 0.2)
    vcoef = v_pos_default(vcoef, 2.5)
    mamode = v_mamode(mamode, "ema")
    offset = v_offset(offset)

    # Calculate
    typical = hlc3(high, low, close)
    change = typical.diff()
    returns = log(typical.where(typical > 0)).diff()
    deviation = stdev(returns, length=30, ddof=0)
    cutoff = coef * deviation * close

    average = rolling_sum(volume, length).shift(1) / length
    flow = minimum(volume, vcoef * average)
    flow = flow.where(change > cutoff, 0) - flow.where(change < -cutoff, 0)
    flow = flow.where(cutoff.notna() & average.notna())

    vfi = rolling_sum(flow, length) / average.where(average != 0)
    vfi = ma(mamode, vfi, length=3)
    if vfi is None:
        return

    # Offset
    if offset != 0:
        vfi = vfi.shift(offset)

    # Fill
    if "fillna" in kwargs:
        vfi.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    vfi.name = f"VFI_{length}"
    vfi.category = "volume"

    return vfi
