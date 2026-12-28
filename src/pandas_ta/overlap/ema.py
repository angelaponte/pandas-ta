# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import (
    v_bool,
    v_offset,
    v_pos_default,
    v_series,
    v_talib
)
from pandas_ta.utils._arrays import nb_ema
from pandas_ta.utils._inputs import has_talib
from pandas_ta.utils._windows import finite



def ema(
    close: Series, length: Int = None,
    talib: bool = None, presma: bool = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Exponential Moving Average

    This Moving Average is more responsive than the Simple Moving
    Average (SMA).

    Sources:
        * [investopedia](https://www.investopedia.com/ask/answers/122314/what-exponential-moving-average-ema-formula-and-how-ema-calculated.asp)
        * [stockcharts](https://stockcharts.com/school/doku.php?id=chart_school:technical_indicators:moving_averages)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```10```
        talib (bool): If installed, use TA Lib. Default: ```True```
        presma (bool): Initialize with SMA like TA Lib. Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        adjust (bool): Default: ```False```
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 10)
    close = v_series(close, length)

    if close is None:
        return

    mode_tal = v_talib(talib)
    presma = v_bool(presma, True)
    offset = v_offset(offset)
    adjust = kwargs.setdefault("adjust", False)

    # Calculate
    if has_talib(mode_tal, close) and length > 1 \
        and presma and not adjust:
        from talib import EMA
        ema = EMA(close, length)
    elif adjust:
        ema = close.ewm(span=length, adjust=True, ignore_na=True).mean()
        ema = ema.where(close.notna())
    else:
        # It starts with the average of the first values, or the first value
        ema = nb_ema(
            finite(close.to_numpy()), int(length) if presma else 1,
            2 / (length + 1)
        )
        ema = Series(ema, index=close.index)

    # Offset
    if offset != 0:
        ema = ema.shift(offset)

    # Fill
    if "fillna" in kwargs:
        ema.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    ema.name = f"EMA_{length}"
    ema.category = "overlap"

    return ema
