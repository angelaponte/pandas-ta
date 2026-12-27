# -*- coding: utf-8 -*-
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.overlap.ema import ema
from pandas_ta.utils import v_offset, v_pos_default, v_series, v_talib
from pandas_ta.utils._result import frame



def mmar(
    close: Series,
    length: Int = None, step: Int = None, num_ribbons: Int = None,
    talib: bool = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Moving Average Ribbon

    A group of ```ema``` of increasing periods. The trend is strong when they are
    in order and it changes when they cross.

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The shortest period. Default: ```10```
        step (int): Difference between the periods. Default: ```5```
        num_ribbons (int): Number of averages. Default: ```6```
        talib (bool): If installed, use TA Lib. Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): A column for each average that has enough data
    """
    # Validate
    length = v_pos_default(length, 10)
    step = v_pos_default(step, 5)
    num_ribbons = v_pos_default(num_ribbons, 6)
    close = v_series(close, length)

    if close is None:
        return

    mode_tal = v_talib(talib)
    offset = v_offset(offset)

    # Calculate
    # Without the averages that need more bars than there are
    lengths = [
        length + i * step
        for i in range(min(num_ribbons, close.size))
        if length + i * step <= close.size
    ]
    ribbons = {x: ema(close, length=x, talib=mode_tal) for x in lengths}

    df = frame({
        f"MMAR_{x}": ribbon for x, ribbon in ribbons.items()
        if ribbon is not None
    }, close.index)

    # Offset
    if offset != 0:
        df = df.shift(offset)

    # Fill
    if "fillna" in kwargs:
        df.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    df.name = f"MMAR_{length}_{step}_{num_ribbons}"
    df.category = "overlap"

    return df
