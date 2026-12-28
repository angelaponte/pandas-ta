# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import (
    v_offset,
    v_pos_default,
    v_scalar,
    v_series
)
from pandas_ta.utils._arrays import divide, shift



def np_roc(x, n, k):
    previous = shift(x, n)
    return k * divide(x - previous, previous)


def roc(
    close: Series, length: Int = None,
    scalar: IntFloat = None, talib: bool = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Rate of Change

    This indicator, also (confusingly) known as Momentum, is a pure
    oscillator that quantifies the percent change.

    Sources:
        * [tradingview](https://www.tradingview.com/wiki/Rate_of_Change_(ROC))

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```10```
        scalar (float): Scalar. Default: ```100```
        talib (bool): It has no effect, both are the same. Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is missing if the price before was zero
    """
    # Validate
    length = v_pos_default(length, 10)
    close = v_series(close, length + 1)

    if close is None:
        return

    scalar = v_scalar(scalar, 100)
    offset = v_offset(offset)

    # Calculate
    roc = np_roc(close.to_numpy(), int(length), scalar)
    roc = Series(roc, index=close.index)

    # Offset
    if offset != 0:
        roc = roc.shift(offset)

    # Fill
    if "fillna" in kwargs:
        roc.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    roc.name = f"ROC_{length}"
    roc.category = "momentum"

    return roc
