# -*- coding: utf-8 -*-
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_bool, v_offset, v_series



def _count(x):
    """How many values in a row are True, up to 13"""
    total = x.cumsum()
    return (total - total.where(~x).ffill().fillna(0)).clip(upper=13)


def td_seq(
    close: Series,
    asint: bool = None, show_all: bool = None, offset: Int = None,
    **kwargs: DictLike
) -> DataFrame:
    """TD Sequential

    The setup count of Tom DeMark's Sequential: how many bars in a row closed
    above (up) or below (down) the ```close``` of four bars earlier.

    Sources:
        * Tom DeMark's "The New Science of Technical Analysis" Book

    Parameters:
        close (pd.Series): ```close``` Series
        asint (bool): Return integers, with ```0``` instead of ```na```.
            Default: ```False```
        show_all (bool): Show all counts, from 1 to 13. If ```False```,
            only 6 to 9. Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns
    """
    # Validate
    close = v_series(close, 1)

    if close is None:
        return

    asint = v_bool(asint, False)
    show_all = v_bool(show_all, True)
    offset = v_offset(offset)

    # Calculate
    change = close.diff(4)
    up, down = _count(change > 0), _count(change < 0)

    if show_all:
        up, down = up.where(up > 0), down.where(down > 0)
    else:
        up, down = up.where(up.between(6, 9)), down.where(down.between(6, 9))

    if asint:
        up, down = up.fillna(0).astype(int), down.fillna(0).astype(int)

    _props = "a" if show_all else ""

    df = DataFrame({
        f"TD_SEQ_UP{_props}": up,
        f"TD_SEQ_DN{_props}": down
    }, index=close.index)

    # Offset
    if offset != 0:
        df = df.shift(offset)

    # Fill
    if "fillna" in kwargs:
        df.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    df.name = "TD_SEQ"
    df.category = "momentum"

    return df
