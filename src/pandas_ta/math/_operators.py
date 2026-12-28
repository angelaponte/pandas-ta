# -*- coding: utf-8 -*-
from numpy import isfinite
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int, SeriesFrame
from pandas_ta.utils import v_offset, v_pos_default, v_series
from pandas_ta.utils._windows import nb_rolling_extreme
from pandas_ta.utils._windows import rolling_sum as window_sum

__all__ = [
    "add",
    "cumsum",
    "div",
    "maxindex",
    "minindex",
    "minmax",
    "minmaxindex",
    "mult",
    "rolling_max",
    "rolling_min",
    "rolling_sum",
    "sub",
]


def _finish(
    result: SeriesFrame, name: str, offset: Int, kwargs: dict
) -> SeriesFrame:
    """Offset, fill, name and category"""
    offset = v_offset(offset)
    if offset != 0:
        result = result.shift(offset)

    if "fillna" in kwargs:
        result.fillna(kwargs["fillna"], inplace=True)

    result.name = name
    result.category = "math"
    return result


def _rolling_index(close: Series, length: Int, largest: bool) -> Series:
    """Position in the whole Series of the largest or smallest value of each
    window. The last one if there are equal values."""
    result = nb_rolling_extreme(close.to_numpy(), length, largest)
    return Series(result, index=close.index)


def add(
    series_a: Series, series_b: Series,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Sum of two Series"""
    series_a, series_b = v_series(series_a, 1), v_series(series_b, 1)
    if series_a is None or series_b is None:
        return

    result = series_a + series_b
    return _finish(result, "ADD", offset, kwargs)


def cumsum(close: Series, offset: Int = None, **kwargs: DictLike) -> Series:
    """Sum of all the values until each bar"""
    close = v_series(close, 1)
    if close is None:
        return

    return _finish(close.cumsum(), "CUMSUM", offset, kwargs)


def sub(
    series_a: Series, series_b: Series,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Difference of two Series"""
    series_a, series_b = v_series(series_a, 1), v_series(series_b, 1)
    if series_a is None or series_b is None:
        return

    result = series_a - series_b
    return _finish(result, "SUB", offset, kwargs)


def mult(
    series_a: Series, series_b: Series,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Product of two Series"""
    series_a, series_b = v_series(series_a, 1), v_series(series_b, 1)
    if series_a is None or series_b is None:
        return

    result = series_a * series_b
    return _finish(result, "MULT", offset, kwargs)


def div(
    series_a: Series, series_b: Series,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Quotient of two Series. It is ```na``` where the second one is zero."""
    series_a, series_b = v_series(series_a, 1), v_series(series_b, 1)
    if series_a is None or series_b is None:
        return

    result = series_a / series_b
    return _finish(result.where(isfinite(result)), "DIV", offset, kwargs)


def rolling_max(
    close: Series, length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """The largest value of the last ```length``` values. Default: ```30```"""
    length = v_pos_default(length, 30)
    close = v_series(close, length)
    if close is None:
        return

    result = close.rolling(length).max()
    return _finish(result, f"MAX_{length}", offset, kwargs)


def rolling_min(
    close: Series, length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """The smallest value of the last ```length``` values. Default: ```30```"""
    length = v_pos_default(length, 30)
    close = v_series(close, length)
    if close is None:
        return

    result = close.rolling(length).min()
    return _finish(result, f"MIN_{length}", offset, kwargs)


def rolling_sum(
    close: Series, length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """The sum of the last ```length``` values. Default: ```30```"""
    length = v_pos_default(length, 30)
    close = v_series(close, length)
    if close is None:
        return

    result = window_sum(close, length)
    return _finish(result, f"SUM_{length}", offset, kwargs)


def maxindex(
    close: Series, length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """The position, counted from the first bar of ```close```, of the largest
    of the last ```length``` values, or of the most recent one if some are equal.
    Default: ```30```"""
    length = v_pos_default(length, 30)
    close = v_series(close, length)
    if close is None:
        return

    result = _rolling_index(close, length, True)
    return _finish(result, f"MAXINDEX_{length}", offset, kwargs)


def minindex(
    close: Series, length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """The position, counted from the first bar of ```close```, of the smallest
    of the last ```length``` values, or of the most recent one if some are equal.
    Default: ```30```"""
    length = v_pos_default(length, 30)
    close = v_series(close, length)
    if close is None:
        return

    result = _rolling_index(close, length, False)
    return _finish(result, f"MININDEX_{length}", offset, kwargs)


def minmax(
    close: Series, length: Int = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Both ```rolling_min``` and ```rolling_max```"""
    length = v_pos_default(length, 30)
    close = v_series(close, length)
    if close is None:
        return

    rolling = close.rolling(length)
    result = DataFrame({
        f"MIN_{length}": rolling.min(), f"MAX_{length}": rolling.max()
    }, index=close.index)
    return _finish(result, f"MINMAX_{length}", offset, kwargs)


def minmaxindex(
    close: Series, length: Int = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Both ```minindex``` and ```maxindex```"""
    length = v_pos_default(length, 30)
    close = v_series(close, length)
    if close is None:
        return

    result = DataFrame({
        f"MINIDX_{length}": _rolling_index(close, length, False),
        f"MAXIDX_{length}": _rolling_index(close, length, True)
    }, index=close.index)
    return _finish(result, f"MINMAXINDEX_{length}", offset, kwargs)
