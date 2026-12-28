# -*- coding: utf-8 -*-
from numba import njit
from numpy import empty, nan, sqrt
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import v_bool, v_offset, v_pos_default, v_series, v_weight
from pandas_ta.utils._arrays import divide
from pandas_ta.utils._inputs import skip_missing


@njit(cache=True)
def nb_hwc(x, na, nb, nc, nd):
    """The average, and the standard deviation from it"""
    m = x.size
    result, deviation = empty(m), empty(m)
    last_a = last_v = var = weights = distance = 0.0
    last_f = x[0]
    for i in range(m):
        f = (1.0 - na) * (last_f + last_v + 0.5 * last_a) + na * x[i]
        v = (1.0 - nb) * (last_v + last_a) + nb * (f - last_f)
        a = (1.0 - nc) * last_a + nc * (v - last_v)
        result[i] = f + v + 0.5 * a

        # Of the differences until two bars before. The average starts at the
        # first price, so there is none for it. The weights of the others only
        # have a sum of 1 after many bars, so it is divided by the sum.
        deviation[i] = sqrt(var / weights) if weights > 0 else nan
        if i > 1:
            var = (1.0 - nd) * var + nd * distance ** 2
            weights = (1.0 - nd) * weights + nd
        distance = x[i] - result[i]
        last_a, last_f, last_v = a, f, v
    return result, deviation


@skip_missing
def hwc(
    close: Series, multiplier: IntFloat = None, channels: bool = None,
    na: IntFloat = None, nb: IntFloat = None,
    nc: IntFloat = None, nd: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Holt-Winter Channel

    This indicator creates a three-parameter moving average using the
    "Holt-Winters" method.

    Sources:
        * [rengel8](https://github.com/rengel8) (2021-08-11) based on the
          implementation from "MetaTrader 5"
        * [mql5](https://www.mql5.com/en/code/20857)

    Parameters:
        close (pd.Series): ```close``` Series
        multiplier (float): Channel scalar. Default: ```1```
        channels (bool): Return width and percentage columns.
            Default: ```True```
        na (float): Smoothed series in range ```[0, 1]```. Default: ```0.2```
        nb (float): Trend value in range ```[0, 1]```. Default: ```0.1```
        nc (float): Seasonality value in range ```[0, 1]```. Default: ```0.1```
        nd (float): Channel value in range ```[0, 1]```. Default: ```0.1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 5 columns: average, lower and upper line, width, and
            the position of the price between the lines. 3 columns without
            ```channels```

    Note:
        The position can be very large after the price did not move, because
        the width is close to zero then.
    """
    # Validate
    close = v_series(close, 1)
    multiplier = v_pos_default(multiplier, 1)
    channels = v_bool(channels, True)
    na = v_weight(na, 0.2)
    nb = v_weight(nb, 0.1)
    nc = v_weight(nc, 0.1)
    nd = v_weight(nd, 0.1)
    offset = v_offset(offset)

    if close is None:
        return

    # Calculate Result
    np_close = close.to_numpy()
    result, deviation = nb_hwc(
        np_close, float(na), float(nb), float(nc), float(nd)
    )
    upper = result + multiplier * deviation
    lower = result - multiplier * deviation

    # Aggregate
    hwc = Series(result, index=close.index)
    hwc_upper = Series(upper, index=close.index)
    hwc_lower = Series(lower, index=close.index)
    if channels:
        width = upper - lower
        # percentage price position in the channel
        pctwidth = divide(np_close - lower, width, 0.5)
        hwc_width = Series(width, index=close.index)
        hwc_pctwidth = Series(pctwidth, index=close.index)

    # Offset
    if offset != 0:
        hwc = hwc.shift(offset)
        hwc_upper = hwc_upper.shift(offset)
        hwc_lower = hwc_lower.shift(offset)
        if channels:
            hwc_width = hwc_width.shift(offset)
            hwc_pctwidth = hwc_pctwidth.shift(offset)

    # Fill
    if "fillna" in kwargs:
        hwc.fillna(kwargs["fillna"], inplace=True)
        hwc_upper.fillna(kwargs["fillna"], inplace=True)
        hwc_lower.fillna(kwargs["fillna"], inplace=True)
        if channels:
            hwc_width.fillna(kwargs["fillna"], inplace=True)
            hwc_pctwidth.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    _props = f"_{multiplier}"
    hwc.name = f"HWM{_props}"
    hwc_upper.name = f"HWU{_props}"
    hwc_lower.name = f"HWL{_props}"
    hwc.category = hwc_upper.category = hwc_lower.category = "volatility"

    if channels:
        data = {
            hwc.name: hwc,
            hwc_lower.name: hwc_lower,
            hwc_upper.name: hwc_upper,
            f"HWW{_props}": hwc_width,
            f"HWPCT{_props}": hwc_pctwidth
        }
    else:
        data = {
            hwc.name: hwc,
            hwc_lower.name: hwc_lower,
            hwc_upper.name: hwc_upper
        }
    df = DataFrame(data, index=close.index)
    df.name = f"HWC_{multiplier}"
    df.category = hwc.category

    return df
