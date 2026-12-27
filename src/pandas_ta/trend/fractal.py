# -*- coding: utf-8 -*-
# Adapted from Stock Indicators for .NET (Apache License 2.0), rewritten in Python
# with changes. See THIRD_PARTY_LICENSES.
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_bool, v_pos_default, v_series
from pandas_ta.utils._result import finish



def fractal(
    high: Series, low: Series, left: Int = None, right: Int = None,
    lookahead: bool = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Williams Fractal

    This indicator, by Bill Williams, finds the bars with a high above, or a
    low below, all of the bars around it.

    Sources:
        * [TA Lib](https://ta-lib.org/functions/fractal)
        * [Stock Indicators](https://dotnet.stockindicators.dev/indicators/Fractal/)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        left (int): Number of bars before it. Default: ```2```
        right (int): Number of bars after it. Default: ```2```
        lookahead (bool): Return the price on the bar of the fractal, which is
            only known ```right``` bars later. Default: ```False```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: the price of the high and of the low

    Note:
        By default the price is on the bar where the fractal is complete, so
        it is suitable for backtesting. ```lookahead=True``` is only for
        charts.
    """
    # Validate
    left = v_pos_default(left, 2)
    right = v_pos_default(right, 2)
    _length = left + right + 1
    high = v_series(high, _length)
    low = v_series(low, _length)

    if high is None or low is None:
        return

    shift = -right if v_bool(lookahead, False) else 0

    # Calculate. All of them on the bar where the fractal is complete
    top, bottom = high.shift(right), low.shift(right)
    is_high = (top > high.rolling(right).max()) \
        & (top > high.shift(right + 1).rolling(left).max())
    is_low = (bottom < low.rolling(right).min()) \
        & (bottom < low.shift(right + 1).rolling(left).min())

    # Offset, Fill, Name and Category
    _props = f"_{left}_{right}"
    data = {
        f"FRACTALh{_props}": top.where(is_high).shift(shift),
        f"FRACTALl{_props}": bottom.where(is_low).shift(shift)
    }
    return finish(data, f"FRACTAL{_props}", "trend", high.index, offset, kwargs)
