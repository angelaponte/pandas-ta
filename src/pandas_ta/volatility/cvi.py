# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.overlap import ema
from pandas_ta.utils import v_offset, v_pos_default, v_series, v_talib



def cvi(
    high: Series, low: Series,
    length: Int = None, talib: bool = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Chaikin's Volatility

    Marc Chaikin's percentage change of the average range of the bars. It rises
    sharply near market tops and falls slowly at bottoms.

    Sources:
        * [TA Lib](https://ta-lib.org)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        length (int): The period. Default: ```10```
        talib (bool): If installed, use TA Lib. Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column

    Note:
        It can be very large after bars without a range, because the average
        is close to zero then.
    """
    # Validate
    length = v_pos_default(length, 10)
    high = v_series(high, length)
    low = v_series(low, length)

    if high is None or low is None:
        return

    mode_tal = v_talib(talib)
    offset = v_offset(offset)

    # Calculate
    average = ema(high - low, length=length, talib=mode_tal)
    # Long after the last range, its rest in the average is not a range
    average = average.mask(average <= 1e-12 * high.abs(), 0.0)
    previous = average.shift(length)
    cvi = 100 * (average - previous) / previous.where(previous != 0)
    cvi = cvi.mask((average == 0) & (previous == 0), 0.0)

    # Offset
    if offset != 0:
        cvi = cvi.shift(offset)

    # Fill
    if "fillna" in kwargs:
        cvi.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    cvi.name = f"CVI_{length}"
    cvi.category = "volatility"

    return cvi
