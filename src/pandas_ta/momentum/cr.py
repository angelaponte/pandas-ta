# -*- coding: utf-8 -*-
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int, IntFloat, List
from pandas_ta.utils import v_list, v_pos_default, v_series
from pandas_ta.utils._result import finish
from pandas_ta.utils._windows import rolling_sum



def cr(
    high: Series, low: Series, close: Series = None, length: Int = None,
    averages: List = None, scalar: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Energy Index

    Compares how far the price went above and below the average price of the
    previous bar. It also has moving averages of it, that are delayed.

    Sources:
        * [polars_ta](https://github.com/wukan1986/polars_ta)
        * [stockstats](https://github.com/jealous/stockstats)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): Optional ```close``` Series. If given, it uses
            ```hlc3``` instead of ```hl2```. Default: ```None```
        length (int): The period. Default: ```26```
        averages (list): Periods of the moving averages.
            Default: ```[5, 10, 20]```
        scalar (float): Scalar. Default: ```100```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 4 columns, or one more than ```averages``` has
    """
    # Validate
    length = v_pos_default(length, 26)
    averages = [int(x) for x in v_list(averages, [5, 10, 20]) if int(x) > 0]
    high = v_series(high, length + 1)
    low = v_series(low, length + 1)

    if high is None or low is None:
        return

    if close is not None:
        close = v_series(close, length + 1)
        if close is None:
            return

    scalar = v_pos_default(scalar, 100)

    # Calculate
    middle = 0.5 * (high + low) if close is None else (high + low + close) / 3
    middle = middle.shift(1)
    up = rolling_sum((high - middle).clip(lower=0), length)
    down = rolling_sum((middle - low).clip(lower=0), length)
    cr = scalar * up / down.where(down > 0)

    data = {f"CR_{length}": cr}
    for x in averages:
        delay = int(x / 2.5 + 1)
        data[f"CRa_{length}_{x}"] = (rolling_sum(cr, x) / x).shift(delay)

    # Offset, Fill, Name and Category
    return finish(
        data, f"CR_{length}", "momentum", high.index, offset, kwargs
    )
