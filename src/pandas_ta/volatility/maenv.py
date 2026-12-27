# -*- coding: utf-8 -*-
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.ma import ma
from pandas_ta.utils import v_mamode, v_pos_default, v_series
from pandas_ta.utils._result import finish



def maenv(
    close: Series, length: Int = None, percent: IntFloat = None,
    lower_percent: IntFloat = None, mamode: str = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Moving Average Envelope

    A moving average, and two bands at a fixed percentage above and below it.

    Sources:
        * [stockcharts](https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-overlays/moving-average-envelopes)
        * [TA Lib](https://ta-lib.org/functions/maenv)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        percent (float): Distance of the bands. Default: ```2.5```
        lower_percent (float): Distance of the lower band.
            Default: ```percent```
        mamode (str): See ```help(ta.ma)```. Default: ```"sma"```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns
    """
    # Validate
    length = v_pos_default(length, 20)
    close = v_series(close, length)

    if close is None:
        return

    percent = float(v_pos_default(percent, 2.5))
    lower_percent = float(v_pos_default(lower_percent, percent))
    mamode = v_mamode(mamode, "sma")

    # Calculate
    average = ma(mamode, close, length=length)
    if average is None:
        return  # Not enough data

    # Offset, Fill, Name and Category
    _props = f"_{length}_{percent}"
    if lower_percent != percent:
        _props += f"_{lower_percent}"
    data = {
        f"MAEl{_props}": average * (1 - 0.01 * lower_percent),
        f"MAEm{_props}": average,
        f"MAEu{_props}": average * (1 + 0.01 * percent),
    }
    return finish(
        data, f"MAE{_props}", "volatility", close.index, offset, kwargs
    )
