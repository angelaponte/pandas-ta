# -*- coding: utf-8 -*-
from numba import njit
from numpy import empty
from pandas import Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import v_offset, v_series
from pandas_ta.utils._inputs import skip_missing


@njit(cache=True)
def nb_hwma(x, na, nb, nc):
    m = x.size
    result = empty(m)
    last_f, last_v, last_a = x[0], 0.0, 0.0
    for i in range(m):
        f = (1.0 - na) * (last_f + last_v + 0.5 * last_a) + na * x[i]
        v = (1.0 - nb) * (last_v + last_a) + nb * (f - last_f)
        a = (1.0 - nc) * last_a + nc * (v - last_v)
        result[i] = f + v + 0.5 * a
        last_a, last_f, last_v = a, f, v
    return result


@skip_missing
def hwma(
    close: Series,
    na: IntFloat = None, nb: IntFloat = None, nc: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Holt-Winter Moving Average

    This indicator uses a three parameter Holt-Winter Moving Average for
    smoothing.

    Sources:
        * [rengel8](https://github.com/rengel8) based on a publication for
          MetaTrader 5.
        * [mql5](https://www.mql5.com/en/code/20856)

    Parameters:
        close (pd.Series): ```close``` Series
        na (float): Smoothed series parameter (from 0 to 1). Default: ```0.2```
        nb (float): Trend parameter (from 0 to 1). Default: ```0.1```
        nc (float): Seasonality parameter (from 0 to 1). Default: ```0.1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    close = v_series(close, 1)
    na = float(na) if isinstance(na, float) and 0 < na < 1 else 0.2
    nb = float(nb) if isinstance(nb, float) and 0 < nb < 1 else 0.1
    nc = float(nc) if isinstance(nc, float) and 0 < nc < 1 else 0.1
    offset = v_offset(offset)

    if close is None:
        return

    # Calculate
    hwma = Series(nb_hwma(close.to_numpy(), na, nb, nc), index=close.index)

    # Offset
    if offset != 0:
        hwma = hwma.shift(offset)

    # Fill
    if "fillna" in kwargs:
        hwma.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    hwma.name = f"HWMA_{na}_{nb}_{nc}"
    hwma.category = "overlap"

    return hwma
