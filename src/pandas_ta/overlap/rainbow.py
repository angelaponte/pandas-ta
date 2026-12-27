# -*- coding: utf-8 -*-
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.overlap.sma import sma
from pandas_ta.utils import v_offset, v_pos_default, v_series, v_talib
from pandas_ta.utils._result import frame



def rainbow(
    close: Series,
    length: Int = None, num_ribbons: Int = None, talib: bool = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Rainbow Moving Averages

    Mel Widner's rainbow: the ```sma``` of the price, the ```sma``` of that
    ```sma``` and so on.

    Sources:
        * Mel Widner, "Rainbow Charts", Technical Analysis of Stocks & Commodities, July 1997

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```2```
        num_ribbons (int): Number of averages. Default: ```10```
        talib (bool): If installed, use TA Lib. Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): A column for each average
    """
    # Validate
    length = v_pos_default(length, 2)
    num_ribbons = v_pos_default(num_ribbons, 10)
    close = v_series(close, length)

    if close is None:
        return

    mode_tal = v_talib(talib)
    offset = v_offset(offset)

    # Each average needs at least one more bar, the next ones are empty
    num_ribbons = min(num_ribbons, max(close.size, 10))

    # Calculate
    ribbons, average = [], close
    for _ in range(num_ribbons):
        average = sma(average, length=length, talib=mode_tal)
        ribbons.append(average)

    _props = "" if length == 2 else f"_{length}"

    df = frame({
        f"RAINBOW{_props}_{i}": ribbon for i, ribbon in enumerate(ribbons, 1)
    }, close.index)

    # Offset
    if offset != 0:
        df = df.shift(offset)

    # Fill
    if "fillna" in kwargs:
        df.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    df.name = f"RAINBOW_{length}_{num_ribbons}"
    df.category = "overlap"

    return df
