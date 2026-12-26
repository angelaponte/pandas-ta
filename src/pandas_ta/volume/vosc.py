# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.overlap import sma
from pandas_ta.utils import v_offset, v_pos_default, v_series, v_talib



def vosc(
    volume: Series,
    fast: Int = None, slow: Int = None, talib: bool = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Volume Oscillator

    The percentage difference between a fast and a slow ```sma``` of the volume.

    Sources:
        * [tulipindicators](https://tulipindicators.org/vosc)

    Parameters:
        volume (pd.Series): ```volume``` Series
        fast (int): Fast period. Default: ```14```
        slow (int): Slow period. Default: ```28```
        talib (bool): If installed, use TA Lib. Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    fast = v_pos_default(fast, 14)
    slow = v_pos_default(slow, 28)
    if slow < fast:
        fast, slow = slow, fast
    volume = v_series(volume, slow)

    if volume is None:
        return

    mode_tal = v_talib(talib)
    offset = v_offset(offset)

    # Calculate
    fast_ma = sma(volume, length=fast, talib=mode_tal)
    slow_ma = sma(volume, length=slow, talib=mode_tal)
    vosc = 100 * (fast_ma - slow_ma) / slow_ma.where(slow_ma != 0)

    # Offset
    if offset != 0:
        vosc = vosc.shift(offset)

    # Fill
    if "fillna" in kwargs:
        vosc.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    vosc.name = f"VOSC_{fast}_{slow}"
    vosc.category = "volume"

    return vosc
