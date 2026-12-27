# -*- coding: utf-8 -*-
"""Parts that several indicators have in common"""
from numpy import nan, ndarray
from pandas import DataFrame, Series, __version__
from pandas_ta._typing import Any, Dict, DictLike, Int, IntFloat, SeriesFrame
from ._validate import v_offset

# Since version 3, changes of a result never change what it was made of
COPY_ON_WRITE = int(__version__.split(".")[0]) >= 3



def frame(data: Dict[str, Any], index: Any) -> DataFrame:
    """A DataFrame that keeps the arrays that were calculated for it instead of
    a copy, which needs only half of the memory. The ones that can also belong
    to something else, like the data of the user, are copied."""
    columns, seen = {}, set()
    for name, x in data.items():
        if isinstance(x, ndarray) and (x.base is not None or id(x) in seen):
            x = x.copy()
        elif isinstance(x, Series) and not COPY_ON_WRITE:
            x = x.copy()
        seen.add(id(x))
        columns[name] = x
    return DataFrame(columns, index=index, copy=False)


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
        result = frame(data, index)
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
