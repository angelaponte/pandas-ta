# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.overlap import ema
from pandas_ta.utils import v_offset, v_pos_default, v_series, v_talib



def dsp(
    close: Series,
    length: Int = None, talib: bool = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Detrended Synthetic Price

    The price less it's exponential average, which shows it's cycles without the
    trend.

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```14```
        talib (bool): If installed, use TA Lib. Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 14)
    close = v_series(close, length)

    if close is None:
        return

    mode_tal = v_talib(talib)
    offset = v_offset(offset)

    # Calculate
    dsp = close - ema(close, length=length, talib=mode_tal)

    # Offset
    if offset != 0:
        dsp = dsp.shift(offset)

    # Fill
    if "fillna" in kwargs:
        dsp.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    dsp.name = f"DSP_{length}"
    dsp.category = "cycle"

    return dsp
