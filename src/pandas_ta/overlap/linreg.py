# -*- coding: utf-8 -*-
from numpy import arctan, pi
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import (
    v_offset,
    v_pos_default,
    v_series,
    v_talib
)
from pandas_ta.utils._inputs import has_talib
from pandas_ta.utils._windows import nb_rolling_linreg


def linreg(
    close: Series, length: Int = None, talib: bool = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Linear Regression Moving Average

    This indicator is a simplified version of Standard Linear Regression. It is
    one variable rolling regression whereas a Standard Linear Regression is
    between two or more variables.

    Sources:
        * [TA Lib](https://ta-lib.org)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```14```
        talib (bool): If installed, use TA Lib. Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        angle (bool): Returns the slope angle in radians.
            Default: ```False```
        degrees (bool): Return the slope angle in degrees.
            Default: ```False```
        intercept (bool): Return the intercept. Default: ```False```
        r (bool): Return the 'r' correlation. Default: ```False```
        slope (bool): Return the slope. Default: ```False```
        tsf (bool): Return the Time Series Forecast value.
            Default: ```False```
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 14)
    close = v_series(close, length)

    if close is None:
        return

    mode_tal = v_talib(talib)
    offset = v_offset(offset)

    angle = kwargs.pop("angle", False)
    intercept = kwargs.pop("intercept", False)
    degrees = kwargs.pop("degrees", False)
    r = kwargs.pop("r", False)
    slope = kwargs.pop("slope", False)
    tsf = kwargs.pop("tsf", False)

    # Calculate
    np_close = close.to_numpy()

    if has_talib(mode_tal, close, period=length) and not r:
        from talib import LINEARREG, LINEARREG_ANGLE, LINEARREG_INTERCEPT, LINEARREG_SLOPE, TSF
        if tsf:
            linreg = TSF(close, timeperiod=length)
        elif slope:
            linreg = LINEARREG_SLOPE(close, timeperiod=length)
        elif intercept:
            linreg = LINEARREG_INTERCEPT(close, timeperiod=length)
        elif angle:
            linreg = LINEARREG_ANGLE(close, timeperiod=length)  # degrees
            if not degrees:
                linreg *= pi / 180
        else:
            linreg = LINEARREG(close, timeperiod=length)
    else:
        slopes, intercepts = nb_rolling_linreg(np_close, length, bool(r))
        # The order in which the arguments have priority
        if slope:
            linreg = slopes
        elif intercept:
            linreg = slopes + intercepts  # x starts at 1: value of the first bar
        elif angle:
            linreg = arctan(slopes)
            if degrees:
                linreg *= 180 / pi
        elif r:
            linreg = slopes  # The correlation
        elif tsf:
            linreg = slopes * (length + 1) + intercepts
        else:
            linreg = slopes * length + intercepts
        linreg = Series(linreg, index=close.index)

    # Offset
    if offset != 0:
        linreg = linreg.shift(offset)

    # Fill
    if "fillna" in kwargs:
        linreg.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    linreg.name = f"LINREG"
    if slope:
        linreg.name += "m"
    if intercept:
        linreg.name += "b"
    if angle:
        linreg.name += "a"
    if r:
        linreg.name += "r"

    linreg.name += f"_{length}"
    linreg.category = "overlap"

    return linreg
