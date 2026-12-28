# -*- coding: utf-8 -*-
# Adapted from Stock Indicators for .NET (Apache License 2.0), rewritten in Python
# with changes. See THIRD_PARTY_LICENSES.
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_choice, v_lowerbound, v_pos_default, v_series
from pandas_ta.utils._arrays import divide
from pandas_ta.utils._result import finish
from .pivots import (
    METHODS,
    pivot_camarilla,
    pivot_classic,
    pivot_demark,
    pivot_fibonacci,
    pivot_traditional,
    pivot_woodie
)

_LEVELS = ["P", "S1", "S2", "S3", "S4", "R1", "R2", "R3", "R4"]
_FIBONACCI = ["P", "S1", "S2", "S3", "R1", "R2", "R3"]



def rolling_pivots(
    open_: Series, high: Series, low: Series, close: Series,
    length: Int = None, gap: Int = None, method: str = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Rolling Pivot Points

    The ```pivots``` of the previous ```length``` bars, instead of the ones of
    the previous day, week or month. So it does not require dates.

    Sources:
        * [Stock Indicators](https://dotnet.stockindicators.dev/indicators/RollingPivots/)
        * [kand](https://github.com/rust-ta/kand), the levels S5 and R5

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        gap (int): Bars between the period and the current bar, besides the
            previous one. Default: ```0```
        method (str): ```"traditional"```, ```"fibonacci"```, ```"woodie"```,
            ```"classic"```, ```"demark"``` or ```"camarilla"```.
            Default: ```"traditional"```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3, 7, 9 or 11 columns

    Note:
        ```length=1``` with ```method="camarilla"``` is the Expanded Camarilla
        Levels of the previous bar.
    """
    # Validate
    length = v_pos_default(length, 20)
    gap = v_lowerbound(gap, 0, 0, strict=False)
    _length = length + gap + 1
    open_ = v_series(open_, _length)
    high = v_series(high, _length)
    low = v_series(low, _length)
    close = v_series(close, _length)

    if open_ is None or high is None or low is None or close is None:
        return

    method = v_choice(method, "traditional", METHODS)

    # Calculate. The bars before the current one
    shift = gap + 1
    top = high.rolling(length).max().shift(shift).to_numpy()
    bottom = low.rolling(length).min().shift(shift).to_numpy()
    last = close.shift(shift).to_numpy()
    first = open_.shift(shift + length - 1).to_numpy()

    names = _LEVELS
    if method == "camarilla":
        # The levels are from the close, and S5 and R5 are not symmetric
        levels = [last, *pivot_camarilla(top, bottom, last)[1:]]
        r5 = divide(top, bottom) * last
        names = [*_LEVELS, "S5", "R5"]
        levels += [2 * last - r5, r5]
    elif method == "classic":
        levels = pivot_classic(top, bottom, last)
    elif method == "demark":
        names, levels = ["P", "S1", "R1"], pivot_demark(first, top, bottom, last)
    elif method == "fibonacci":
        names, levels = _FIBONACCI, pivot_fibonacci(top, bottom, last)
    elif method == "woodie":
        # Woodie uses the open of the current bar
        levels = pivot_woodie(open_.to_numpy(), top, bottom)
    else:
        method, levels = "traditional", pivot_traditional(top, bottom, last)

    # Offset, Fill, Name and Category
    _props = f"RPIVOTS_{method[:4].upper()}_{length}"
    if gap > 0:
        _props += f"_{gap}"
    data = {f"{_props}_{x}": y for x, y in zip(names, levels)}
    return finish(data, _props, "overlap", close.index, offset, kwargs)
