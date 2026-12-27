# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.overlap import hl2
from pandas_ta.utils import v_drift, v_offset, v_pos_default, v_series



def emv(
    high: Series, low: Series, volume: Series,
    divisor: IntFloat = None, drift: Int = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Ease of Movement

    Richard Arms's Ease of Movement of a single bar: how far the price moves
    relative to the volume. The ```eom``` is it's average.

    Sources:
        * [tulipindicators](https://tulipindicators.org/emv)
        * [TA Lib](https://ta-lib.org)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        volume (pd.Series): ```volume``` Series
        divisor (float): Scales the volume. Default: ```10_000```
        drift (int): Difference amount. Default: ```1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    high = v_series(high, 2)
    low = v_series(low, 2)
    volume = v_series(volume, 2)

    if high is None or low is None or volume is None:
        return

    divisor = v_pos_default(divisor, 10_000)
    drift = v_drift(drift)
    offset = v_offset(offset)

    # Calculate
    hl_range = high - low
    distance = hl2(high, low).diff(drift)
    box_ratio = (volume / divisor) / hl_range.where(hl_range != 0)
    emv = distance / box_ratio.where(box_ratio != 0)
    emv = emv.mask(hl_range == 0, 0.0)

    # Offset
    if offset != 0:
        emv = emv.shift(offset)

    # Fill
    if "fillna" in kwargs:
        emv.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    emv.name = "EMV"
    emv.category = "volume"

    return emv
