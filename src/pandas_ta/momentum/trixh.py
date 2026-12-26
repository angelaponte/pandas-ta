# -*- coding: utf-8 -*-
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.momentum.trix import trix
from pandas_ta.utils import (
    v_drift,
    v_offset,
    v_pos_default,
    v_scalar,
    v_series,
    v_talib
)



def trixh(
    close: Series,
    length: Int = None, signal: Int = None, scalar: IntFloat = None,
    talib: bool = None, drift: Int = None, offset: Int = None,
    **kwargs: DictLike
) -> DataFrame:
    """Trix Histogram

    The ```trix``` with a histogram, the difference to it's signal line.

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```18```
        signal (int): Signal period. Default: ```9```
        scalar (float): How much to magnify. Default: ```100```
        talib (bool): If installed, use TA Lib. Default: ```True```
        drift (int): Difference amount. Default: ```1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns
    """
    # Validate
    length = v_pos_default(length, 18)
    signal = v_pos_default(signal, 9)
    if length < signal:
        length, signal = signal, length
    close = v_series(close, length)

    if close is None:
        return

    scalar = v_scalar(scalar, 100)
    mode_tal = v_talib(talib)
    drift = v_drift(drift)
    offset = v_offset(offset)

    # Calculate
    df_ = trix(
        close, length=length, signal=signal, scalar=scalar,
        drift=drift, talib=mode_tal
    )
    if df_ is None:
        return
    trix_, trix_signal = df_.iloc[:, 0], df_.iloc[:, 1]

    _props = f"_{length}_{signal}"

    df = DataFrame({
        f"TRIX{_props}": trix_,
        f"TRIXs{_props}": trix_signal,
        f"TRIXh{_props}": trix_ - trix_signal
    }, index=close.index)

    # Offset
    if offset != 0:
        df = df.shift(offset)

    # Fill
    if "fillna" in kwargs:
        df.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    df.name = f"TRIXH{_props}"
    df.category = "momentum"

    return df
