# -*- coding: utf-8 -*-
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.cycle._hilbert import hilbert
from pandas_ta.utils import v_offset, v_series, v_talib
from pandas_ta.utils._inputs import has_talib, skip_missing



@skip_missing
def ht_phasor(
    close: Series,
    talib: bool = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Hilbert Transform - Phasor Components

    The in-phase and quadrature components of the dominant cycle of the price.

    Sources:
        * John F Ehlers's "Rocket Science for Traders" Book
        * [TA Lib](https://ta-lib.org)

    Parameters:
        close (pd.Series): ```close``` Series
        talib (bool): If installed, use TA Lib. Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns
    """
    # Validate
    close = v_series(close, 2)

    if close is None:
        return

    mode_tal = v_talib(talib)
    offset = v_offset(offset)

    # Calculate
    if has_talib(mode_tal, close):
        from talib import HT_PHASOR
        inphase, quadrature = HT_PHASOR(close)
    else:
        ht = hilbert(close, phase=False)
        inphase, quadrature = ht["inphase"], ht["quadrature"]

    df = DataFrame({
        "HT_PHASOR_INPHASE": inphase,
        "HT_PHASOR_QUAD": quadrature
    }, index=close.index)

    # Offset
    if offset != 0:
        df = df.shift(offset)

    # Fill
    if "fillna" in kwargs:
        df.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    df.name = "HT_PHASOR"
    df.category = "cycle"

    return df
