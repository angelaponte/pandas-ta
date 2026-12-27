# -*- coding: utf-8 -*-
from numpy import int64, nan, zeros
from numba import njit
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import (
    v_bool,
    v_int,
    v_offset,
    v_pos_default,
    v_series
)



@njit(cache=True)
def nb_exhc(x, n, cap, lb, ub, show_all):
    """Number of consecutive bars that are lower (or higher) than ```n``` bars
    before"""
    m = x.size
    down, up = zeros(m), zeros(m)
    dn_count = up_count = 0
    for i in range(n, m):
        dn_count = dn_count + 1 if x[i] < x[i - n] else 0
        up_count = up_count + 1 if x[i] > x[i - n] else 0
        dn = min(dn_count, cap) if cap > 0 else dn_count
        up_ = min(up_count, cap) if cap > 0 else up_count
        if show_all or lb <= dn <= ub:
            down[i] = dn
        if show_all or lb <= up_ <= ub:
            up[i] = up_
    return down, up


def exhc(
    close: Series, length: Int = None, cap: Int = None,
    asint: bool = None, show_all: bool = None, nozeros: bool = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Exhaustion Count

    This indicator attempts to identify rising/falling exhaustion.

    Sources:
        * [demark](https://demark.com)
        * [practicaltechnicalanalysis](http://practicaltechnicalanalysis.blogspot.com/2013/01/tom-demark-sequential.html)

    Parameters:
        close (pd.Series): Series of close's
        length (int): The period. Default: ```4```
        cap (int): Count cap. For no cap, set to ```0```. Default: ```13```
        show_all (bool): Counts 1 - 13. For 6 - 9, set to ```False```.
            Default: ```True```
        asint (bool): Returns as ```Int```. Default: ```False```
        nozeros (bool): Replace zeros with ```np.nan```. Default: ```False```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns

    Note:
        Similar to TD Sequential
    """
    # Validate
    length = v_pos_default(length, 4)
    close = v_series(close, length + 1)

    if close is None:
        return

    cap = v_int(cap, 13, -1)
    show_all = v_bool(show_all, True)
    asint = v_bool(asint, False)
    nozeros = v_bool(nozeros, False)
    offset = v_offset(offset)

    # Calculate
    np_close = close.to_numpy()
    dn, up = nb_exhc(np_close, length, cap, 6, 9, show_all)

    if asint:
        dn = dn.astype(int64)
        up = up.astype(int64)

    # Name and Category
    data = {
        "EXHC_DNa" if show_all else "EXHC_DN": dn,
        "EXHC_UPa" if show_all else "EXHC_UP": up
    }
    df = DataFrame(data, index=close.index)
    df.name = "EXHCa" if show_all else "EXHC"
    df.category = "momentum"

    if nozeros:
        df.replace({0: nan}, inplace=True)

     # Offset
    if offset != 0:
        df = df.shift(offset)

    # Fill
    if "fillna" in kwargs:
        df.fillna(kwargs["fillna"], inplace=True)

    return df
