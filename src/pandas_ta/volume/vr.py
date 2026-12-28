# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import v_drift, v_pos_default, v_series
from pandas_ta.utils._result import finish
from pandas_ta.utils._windows import rolling_sum



def vr(
    close: Series, volume: Series, length: Int = None,
    scalar: IntFloat = None, drift: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Volume Variation Index

    Compares the volume of the bars where the price increased with the one of
    the bars where it decreased. Half of the volume of the other bars counts
    for each side. It is ```100``` if both are equal.

    Sources:
        * [polars_ta](https://github.com/wukan1986/polars_ta)
        * [stockstats](https://github.com/jealous/stockstats)

    Parameters:
        close (pd.Series): ```close``` Series
        volume (pd.Series): ```volume``` Series
        length (int): The period. Default: ```26```
        scalar (float): Scalar. Default: ```100```
        drift (int): Difference amount. Default: ```1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 26)
    drift = v_drift(drift)
    _length = length + abs(drift)
    close = v_series(close, _length)
    volume = v_series(volume, _length)

    if close is None or volume is None:
        return

    scalar = v_pos_default(scalar, 100)

    # Calculate
    change = close.diff(drift)
    volume = volume.where(change.notna())
    unchanged = 0.5 * volume.where(~(change != 0), 0)
    up = rolling_sum(volume.where(~(change <= 0), 0) + unchanged, length)
    down = rolling_sum(volume.where(~(change >= 0), 0) + unchanged, length)
    vr = scalar * up / down.where(down > 0)

    # Offset, Fill, Name and Category
    return finish(vr, f"VR_{length}", "volume", close.index, offset, kwargs)
