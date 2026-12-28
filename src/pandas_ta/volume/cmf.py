# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_offset, v_pos_default, v_series
from pandas_ta.utils._arrays import divide
from pandas_ta.utils._windows import rolling_sum



def cmf(
    high: Series, low: Series, close: Series, volume: Series,
    open_: Series = None, length: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Chaikin Money Flow

    This indicator attempts to quantify money flow.

    Sources:
        * [stockcharts](https://stockcharts.com/school/doku.php?id=chart_school:technical_indicators:chaikin_money_flow_cmf)
        * [tradingview](https://www.tradingview.com/wiki/Chaikin_Money_Flow_(CMF))

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        volume (pd.Series): ```volume``` Series
        open_ (pd.Series): Optional ```open``` Series, which is used instead
            of the high and the low. Default: ```None```
        length (int): The period. Default: ```20```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        min_periods (int): Number of values that a result needs.
            Default: ```length```
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column

    Note:
        Commonly used with Accumulation/Distribution [ad](volume.md/#src.pandas_ta.volume.ad.ad)
    """
    # Validate
    length = v_pos_default(length, 20)
    if "min_periods" in kwargs and kwargs["min_periods"] is not None:
        min_periods = int(kwargs["min_periods"])
    else:
        min_periods = length
    _length = max(length, min_periods)
    high = v_series(high, _length)
    low = v_series(low, _length)
    close = v_series(close, _length)
    volume = v_series(volume, _length)

    if high is None or low is None or close is None or volume is None:
        return

    offset = v_offset(offset)

    # Calculate
    if open_ is not None:
        open_ = v_series(open_)
        ad = close - open_  # AD with Open
    else:
        ad = 2 * close - (high + low)  # AD with High, Low, Close

    high_low_range = high - low
    ad *= volume / high_low_range
    ad = ad.mask(high_low_range == 0, 0)  # No range, no flow
    cmf = Series(divide(
        rolling_sum(ad, length, min_periods),
        rolling_sum(volume, length, min_periods), 0
    ), index=close.index)

    # Offset
    if offset != 0:
        cmf = cmf.shift(offset)

    # Fill
    if "fillna" in kwargs:
        cmf.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    cmf.name = f"CMF_{length}"
    cmf.category = "volume"

    return cmf
