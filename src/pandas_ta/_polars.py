# -*- coding: utf-8 -*-
"""Support for Polars

Every function that takes a Pandas Series or DataFrame also takes those of
Polars, and then its results are also from Polars. For ```df.ta``` of a Polars
DataFrame see ```_polars_core.py```.

The calculation is the same: only the columns that an indicator uses are
converted. Missing values are ```null``` in Polars and ```NaN``` in Pandas.
"""
from functools import wraps
from inspect import signature

from numpy import ndarray
from pandas import DataFrame, DatetimeIndex, Index, RangeIndex, Series, isna
from pandas_ta._typing import Any, Callable, List, Tuple

try:
    import polars as pl
except ImportError:
    pl = None

__all__ = ["with_polars"]


# If Polars is not installed, nothing is an instance of an empty tuple
_DATA: Tuple = () if pl is None else (pl.Series, pl.DataFrame)
_LAZY: Tuple = () if pl is None else (pl.Expr, pl.LazyFrame)
_ANY: Tuple = _DATA + _LAZY

# Preferred names if there is more than one column with dates
_DATES: Tuple[str, ...] = ("timestamp", "datetime", "date", "time", "index")



def is_polars(args: Tuple, kwargs: dict) -> bool:
    """Whether any argument is from Polars"""
    for x in args:
        if isinstance(x, _ANY):
            return True
    for x in kwargs.values():
        if isinstance(x, _ANY):
            return True
    return False


# From Polars to Pandas
def dates_column(df: Any) -> str:
    """The name of the column with the dates, or None"""
    columns = [
        x for x, kind in df.schema.items()
        if kind == pl.Date or kind == pl.Datetime
    ]
    if len(columns) > 1:
        names = {x.lower(): x for x in reversed(columns)}
        return next((names[x] for x in _DATES if x in names), None)
    return columns[0] if columns else None


def to_index(series: Any) -> Index:
    """The dates of a Polars Series, or any other values, as an Index"""
    zone = getattr(series.dtype, "time_zone", None)
    if zone is not None:
        utc = series.dt.convert_time_zone("UTC").dt.replace_time_zone(None)
        return DatetimeIndex(
            utc.to_numpy(), name=series.name
        ).tz_localize("UTC").tz_convert(zone)
    if series.dtype == pl.Date or series.dtype == pl.Datetime:
        return DatetimeIndex(series.to_numpy(), name=series.name)
    return Index(series.to_numpy(), name=series.name)


def to_pandas_series(series: Any, index: Index = None) -> Series:
    """A copy, so that nothing can modify the data of Polars. The code that
    Numba compiled is also only for arrays that can be modified."""
    kind = series.dtype
    if getattr(kind, "time_zone", None) is not None:
        return Series(to_index(series), index=index, name=series.name)
    if kind.is_decimal():
        series = series.cast(pl.Float64)
    elif kind.is_unsigned_integer():
        # The difference of two volumes can be negative
        series = series.cast(pl.Float64 if kind == pl.UInt64 else pl.Int64)
    return Series(series.to_numpy(writable=True), index=index, name=series.name)


def to_pandas(df: Any, dates: Any = None) -> DataFrame:
    """All of the columns. The one with the dates is the index."""
    index = RangeIndex(df.height) if dates is None else to_index(dates)
    data = {
        x.name: to_pandas_series(x, index) for x in df.get_columns()
        if dates is None or x.name != dates.name
    }
    return DataFrame(data, index=index)


# From Pandas to Polars
def _values(name: str, values: Any) -> Any:
    """A Polars Series from an Array or Index"""
    name = "" if name is None else str(name)
    zone = getattr(values, "tz", None)
    if zone is not None:
        naive = values.tz_convert("UTC").tz_localize(None).to_numpy()
        return pl.Series(name, naive).dt.replace_time_zone("UTC") \
            .dt.convert_time_zone(str(zone))
    values = values if hasattr(values, "strides") else values.to_numpy()
    if values.dtype.kind == "f":
        return pl.Series(name, values, nan_to_null=True)
    if values.dtype.kind in "iubmM":
        return pl.Series(name, values)
    return pl.Series(
        name, [None if isna(x) else x for x in values.tolist()], strict=False
    )


def to_series(series: Series) -> Any:
    if getattr(series.dtype, "tz", None) is not None:
        return _values(series.name, DatetimeIndex(series))
    return _values(series.name, series.to_numpy())


def to_frame(df: DataFrame, index: Index = None, dates: Any = None) -> Any:
    """The index is the first column if it is not ```index```"""
    columns = [to_series(df.iloc[:, i]) for i in range(df.shape[1])]
    if index is None or not same_index(df.index, index):
        name = df.index.name
        if name is None:
            name = "index" if dates is None else dates.name
        first = _values(name, df.index)
        # Not if to_utc() changed the time zone
        if dates is not None and first.dtype.is_temporal() and (
            getattr(first.dtype, "time_zone", None)
            == getattr(dates.dtype, "time_zone", None)
        ):
            first = first.cast(dates.dtype)
        columns.insert(0, first)
    return pl.DataFrame(columns)


def same_index(a: Index, b: Index) -> bool:
    return a is b or (len(a) == len(b) and a.equals(b))


def to_polars(result: Any, index: Index = None, dates: Any = None) -> Any:
    """The result of a function. Anything that is not from Pandas remains as
    it is."""
    if isinstance(result, Series):
        if index is None or same_index(result.index, index):
            return to_series(result)
        return to_frame(result.to_frame(), index, dates)
    if isinstance(result, DataFrame):
        return to_frame(result, index, dates)
    if isinstance(result, ndarray) and index is not None \
        and result.shape == (len(index),):
        return _values(None, result)
    if isinstance(result, tuple):
        return tuple(to_polars(x, index, dates) for x in result)
    return result


# Functions
def _dates(timestamps: Any, args: List) -> Tuple[Any, Index]:
    """The dates, and the index for the arguments of the same length"""
    if timestamps is None:
        frame = next((x for x in args if isinstance(x, pl.DataFrame)), None)
        name = None if frame is None else dates_column(frame)
        if name is not None:
            timestamps = frame.get_column(name)
        else:
            # With a Pandas Series, both have to use the same index
            return None, next(
                (x.index for x in args if isinstance(x, (Series, DataFrame))),
                None
            )
    if isinstance(timestamps, pl.Series):
        return timestamps, to_index(timestamps)
    if isinstance(timestamps, Series):
        timestamps = timestamps.array
    index = DatetimeIndex(timestamps)
    return _values(index.name or "timestamps", index), index


def call(function: Callable, args: Tuple, kwargs: dict) -> Any:
    """Calls a function with arguments from Polars"""
    timestamps = kwargs.pop("timestamps", None)
    given = [*args, *kwargs.values()]
    if any(isinstance(x, _LAZY) for x in given):
        raise TypeError(
            f"[X] {function.__name__}() requires a Polars Series, not an "
            "expression or LazyFrame. Use df[\"close\"], or map_batches() of "
            "the expression"
        )
    dates, index = _dates(timestamps, given)
    lengths = [len(x) for x in given if isinstance(x, (*_DATA, Series, DataFrame))]
    if index is None or len(index) not in lengths:
        if dates is not None and lengths:
            raise ValueError(
                f"[X] There are {len(index)} timestamps for {lengths[0]} values"
            )
        index = RangeIndex(lengths[0] if lengths else 0)

    def convert(x):
        if isinstance(x, pl.Series):
            return to_pandas_series(x, index if len(x) == len(index) else None)
        if isinstance(x, pl.DataFrame):
            return to_pandas(x, dates)
        return x

    result = function(
        *[convert(x) for x in args], **{k: convert(x) for k, x in kwargs.items()}
    )
    # The rows of a DataFrame keep their dates
    is_frame = dates is not None and any(isinstance(x, pl.DataFrame) for x in given)
    return to_polars(result, None if is_frame else index, dates)


def with_polars(function: Callable) -> Callable:
    """The function also accepts a Polars Series or DataFrame. Then it also has
    the argument ```timestamps```, for the functions that need dates."""
    if hasattr(function, "has_polars"):
        return function

    @wraps(function)
    def wrapper(*args, **kwargs):
        if is_polars(args, kwargs):
            return call(function, args, kwargs)
        return function(*args, **kwargs)

    wrapper.has_polars = True
    return wrapper


def install(package: Any) -> None:
    """The utilities that take a Series or DataFrame, see ```with_polars()```.
    The library itself keeps using the original functions."""
    if pl is None:
        return
    for name in package.utils.__all__:
        function = getattr(package.utils, name)
        if isinstance(function, type) or not callable(function) \
            or hasattr(function, "has_polars") or name.startswith(("nb_", "v_")):
            continue
        try:
            kinds = [str(x.annotation) for x in signature(function).parameters.values()]
        except (TypeError, ValueError):
            continue
        if any("Series" in x or "DataFrame" in x for x in kinds):
            function = with_polars(function)
            setattr(package.utils, name, function)
            setattr(package, name, function)
