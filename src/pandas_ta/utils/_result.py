# -*- coding: utf-8 -*-
"""Parts that several indicators have in common"""
from numpy import nan
from pandas import DataFrame, Series
from pandas_ta._typing import Any, Dict, DictLike, Int, IntFloat, SeriesFrame
from ._validate import v_offset



def finish(
    data: Any, name: str, category: str, index: Any,
    offset: Int = None, kwargs: DictLike = None
) -> SeriesFrame:
    """The result of an indicator, with the offset, filled missing values,
    name and category.

    Parameters:
        data (dict | np.array | pd.Series): A dictionary with the columns of a
            DataFrame, or the values of a Series.
        name (str): Name of the result
        category (str): Category of the indicator
        index (pd.Index): Index of the result
        offset (int): Post shift. Default: ```0```
        kwargs (dict): The keyword arguments of the indicator
    """
    if isinstance(data, dict):
        result = DataFrame(data, index=index)
    else:
        result = Series(data, index=index)

    offset = v_offset(offset)
    if offset != 0:
        result = result.shift(offset)

    if kwargs is not None and "fillna" in kwargs:
        result = result.fillna(kwargs["fillna"])

    result.name = name
    result.category = category
    return result


def seeded_ewm(x: Series, length: Int, alpha: IntFloat) -> Series:
    """Exponential moving average that starts with the average of the first
    ```length``` valid values"""
    if x.count() < length:
        return Series(nan, index=x.index)
    first = int(x.notna().to_numpy().argmax())
    start = first + length - 1
    seed = x.iloc[first:start + 1].mean()
    x = x.copy()
    x.iloc[:start] = nan
    x.iloc[start] = seed
    return x.ewm(alpha=alpha, adjust=False).mean()
