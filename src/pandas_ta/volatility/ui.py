# -*- coding: utf-8 -*-
from numpy import sqrt
from pandas import Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.overlap import sma
from pandas_ta.utils import v_offset, v_pos_default, v_series
from pandas_ta.utils._windows import rolling_sum



def ui(
    close: Series, length: Int = None, scalar: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Ulcer Index

    This indicator, by Peter Martin, attempts to quantify downside volatility
    with a Quadratic Mean.

    Sources:
        * [tangotools](http://www.tangotools.com/ui/ui.htm)
        * [tradingtechnologies](https://library.tradingtechnologies.com/trade/chrt-ti-ulcer-index.html)
        * [wikipedia](https://en.wikipedia.org/wiki/Ulcer_index)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```14```
        scalar (float): Bands scalar. Default: ```100```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        everget (value): Use the average of the squares instead of their sum,
            so the results are smaller by the factor ```sqrt(length)```.
            Default: ```False```
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 14)
    scalar = v_pos_default(scalar, 100)
    close = v_series(close, 2 * length - 1)

    if close is None:
        return

    offset = v_offset(offset)

    # Calculate
    highest_close = close.rolling(length).max()
    downside = scalar * (close - highest_close) / highest_close
    d2 = downside * downside

    everget = kwargs.pop("everget", False)
    if everget:
        # Everget uses SMA instead of SUM for calculation
        _ui = sma(d2, length)
    else:
        _ui = rolling_sum(d2, length)
    ui = sqrt(_ui / length)

    # Offset
    if offset != 0:
        ui = ui.shift(offset)

    # Fill
    if "fillna" in kwargs:
        ui.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    ui.name = f"UI{'' if not everget else 'e'}_{length}"
    ui.category = "volatility"

    return ui
