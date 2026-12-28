# -*- coding: utf-8 -*-
"""What the indicators do with their data before they calculate, see
```with_defaults()```: all the values of a bar belong to the same date, and one
missing value does not spoil all of the results after it."""
from functools import wraps
from inspect import signature
from itertools import chain
from os.path import dirname, join
from warnings import warn

from numpy import any as any_
from numpy import (
    arange,
    bool_,
    float64,
    full,
    isfinite,
    isinf,
    isnan,
    nan,
    number
)
from pandas import DataFrame, DatetimeIndex, Index, PeriodIndex, Series
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from pandas_ta._typing import Any, Array, Callable, DictLike, Int, Tuple
from pandas_ta.maps import Imports
from ._validate import v_offset

# A warning is about the line that has called Pandas TA
_PACKAGE: str = join(dirname(dirname(__file__)), "")


def _has_dates(index: Index) -> bool:
    return isinstance(index, (DatetimeIndex, PeriodIndex))


def _align(x: Any, index: Index) -> Any:
    """The rows of ```x``` that belong to the bars of ```index```"""
    if x.index is index or x.index.equals(index):
        return x
    if type(x.index) is type(index) and _has_dates(index):
        if isinstance(index, DatetimeIndex) \
            and (x.index.tz is None) != (index.tz is None):
            raise ValueError(
                "[X] Either all of the Series need a time zone, or none of them"
            )
        if not x.index.is_unique:
            raise ValueError(
                "[X] The dates of the Series are different and some of them are"
                " repeated, so it is not known which values belong together"
            )
        return x.reindex(index)
    if len(x) != len(index):
        raise ValueError("[X] The Series must have the same size")
    return x.set_axis(index)


def align(args: Tuple, kwargs: DictLike) -> Tuple[Tuple, DictLike]:
    """All Series and DataFrames with the index of the first one

    If their dates are not the same, each bar gets the value of its own date,
    or a missing value if there is none. So the value of a later date is never
    used for an earlier bar. Without dates they are combined by position.
    """
    kinds = (Series, DataFrame)
    given = [x for x in chain(args, kwargs.values()) if isinstance(x, kinds)]
    if not given:
        return args, kwargs
    index = given[0].index
    if _has_dates(index) and not index.is_monotonic_increasing:
        warn(
            "The dates are not in ascending order. All indicators expect the"
            " oldest bar first, or else they use bars of later dates. Sort"
            " them, i.e. with df.sort_index(). If the rows are of several"
            " symbols, calculate the indicators of each symbol on its own.",
            UserWarning, skip_file_prefixes=(_PACKAGE,)
        )
    if all(x.index is index for x in given):
        return args, kwargs

    def aligned(x):
        return _align(x, index) if isinstance(x, kinds) else x

    return (
        tuple(aligned(x) for x in args),
        {name: aligned(x) for name, x in kwargs.items()}
    )


def has_talib(talib: bool, *series: Series, period: Int = 2) -> bool:
    """Whether TA Lib is installed, wanted and has the right results. After a
    missing value it has none anymore, or wrong ones. That does not matter for
    the missing values before the first complete bar. Many of its indicators
    do not have a ```period``` of one bar."""
    if not (Imports["talib"] and talib) or period < 2:
        return False
    missing = False
    for x in series:
        missing = missing | isnan(x.to_numpy())
    if not any_(missing):
        return True
    return not missing[missing.argmin():].any()


def _numbers(series: Series) -> Array | None:
    kind = series.dtype
    if kind == float64:
        return series.to_numpy()
    if is_numeric_dtype(kind) and not is_bool_dtype(kind):
        return series.to_numpy(dtype=float64, na_value=nan)


def plain_numbers(args: Tuple, kwargs: DictLike) -> Tuple[Tuple, DictLike]:
    """Numbers of NumPy as numbers of Python. Several indicators only know the
    latter, and used their default instead of an ```np.int64(1)```."""
    def plain(x):
        return x.item() if isinstance(x, (bool_, number)) else x

    return tuple(map(plain, args)), {k: plain(x) for k, x in kwargs.items()}


def finite_values(args: Tuple, kwargs: DictLike) -> Tuple[Tuple, DictLike]:
    """Infinite values are replaced by missing values"""
    changed = {}
    for name, x in chain(enumerate(args), kwargs.items()):
        values = _numbers(x) if isinstance(x, Series) else None
        if values is not None and isinf(values).any():
            changed[name] = x.where(isfinite(values))
    if changed:
        args = tuple(changed.get(i, x) for i, x in enumerate(args))
        kwargs = {name: changed.get(name, x) for name, x in kwargs.items()}
    return args, kwargs


def from_first(function: Callable, x: Series, *args, **kwargs) -> Series | None:
    """The average ```function``` of the values of ```x``` from its first one
    on. Several averages have no result for a Series that starts later."""
    first = int(x.notna().to_numpy().argmax())
    average = function(x.iloc[first:], *args, **kwargs)
    if average is None:
        return
    result = full(len(x), nan)
    result[first:] = average.to_numpy()  # A date can be there more than once
    return Series(result, index=x.index)


def skip_missing(function: Callable) -> Callable:
    """For indicators where each result depends on the one before it

    They only get the bars that have all of the values. The other bars have no
    result, and they do not change the results of the bars after them.
    """
    parameters = signature(function)

    @wraps(function)
    def indicator(*args, **kwargs):
        series = [x for x in chain(args, kwargs.values()) if isinstance(x, Series)]
        if not series or any(len(x) != len(series[0]) for x in series):
            return function(*args, **kwargs)
        missing = series[0].isna().to_numpy()
        for x in series[1:]:
            missing = missing | x.isna().to_numpy()
        if not missing.any():
            return function(*args, **kwargs)

        given = parameters.bind(*args, **kwargs).arguments
        given.update(given.pop("kwargs", {}))
        offset = v_offset(given.pop("offset", None))
        fill = "fillna" in given, given.pop("fillna", None)
        result = function(**{
            name: x[~missing] if isinstance(x, Series) else x
            for name, x in given.items()
        })
        if result is None:
            return

        name, category = result.name, result.category
        rows = full(missing.size, -1)  # There is no row with this number
        rows[~missing] = arange(len(result))
        result = result.set_axis(range(len(result))).reindex(rows)
        result = result.set_axis(series[0].index)
        if offset != 0:
            result = result.shift(offset)
        if fill[0]:
            result = result.fillna(fill[1])
        result.name, result.category = name, category
        return result

    return indicator
