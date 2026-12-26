# -*- coding: utf-8 -*-
import numpy as np
from pandas import Series
from pandas_ta._typing import Callable, DictLike, Int
from pandas_ta.utils import v_offset, v_series

__all__ = [
    "acos",
    "asin",
    "atan",
    "ceil",
    "cos",
    "cosh",
    "exp",
    "floor",
    "ln",
    "log10",
    "npabs",
    "npround",
    "sin",
    "sinh",
    "sqrt",
    "tan",
    "tanh",
    "todeg",
    "torad",
    "trunc",
]



def _transform(
    close: Series, function: Callable, name: str, offset: Int, kwargs: dict
) -> Series:
    """Applies a Numpy function. Values where it is not defined are ```na```."""
    close = v_series(close, 1)
    if close is None:
        return

    offset = v_offset(offset)

    with np.errstate(all="ignore"):
        result = Series(function(close.to_numpy()), index=close.index)
    result = result.where(np.isfinite(result))

    # Offset
    if offset != 0:
        result = result.shift(offset)

    # Fill
    if "fillna" in kwargs:
        result.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    result.name = name
    result.category = "math"

    return result


def acos(close: Series, offset: Int = None, **kwargs: DictLike) -> Series:
    """Arccosine, in radians"""
    return _transform(close, np.arccos, "ACOS", offset, kwargs)


def asin(close: Series, offset: Int = None, **kwargs: DictLike) -> Series:
    """Arcsine, in radians"""
    return _transform(close, np.arcsin, "ASIN", offset, kwargs)


def atan(close: Series, offset: Int = None, **kwargs: DictLike) -> Series:
    """Arctangent, in radians"""
    return _transform(close, np.arctan, "ATAN", offset, kwargs)


def ceil(close: Series, offset: Int = None, **kwargs: DictLike) -> Series:
    """The smallest integer that is not less than each value"""
    return _transform(close, np.ceil, "CEIL", offset, kwargs)


def cos(close: Series, offset: Int = None, **kwargs: DictLike) -> Series:
    """Cosine of an angle in radians"""
    return _transform(close, np.cos, "COS", offset, kwargs)


def cosh(close: Series, offset: Int = None, **kwargs: DictLike) -> Series:
    """Hyperbolic cosine"""
    return _transform(close, np.cosh, "COSH", offset, kwargs)


def exp(close: Series, offset: Int = None, **kwargs: DictLike) -> Series:
    """The number _e_ raised to each value"""
    return _transform(close, np.exp, "EXP", offset, kwargs)


def floor(close: Series, offset: Int = None, **kwargs: DictLike) -> Series:
    """The largest integer that is not greater than each value"""
    return _transform(close, np.floor, "FLOOR", offset, kwargs)


def ln(close: Series, offset: Int = None, **kwargs: DictLike) -> Series:
    """Natural logarithm"""
    return _transform(close, np.log, "LN", offset, kwargs)


def log10(close: Series, offset: Int = None, **kwargs: DictLike) -> Series:
    """Logarithm with base 10"""
    return _transform(close, np.log10, "LOG10", offset, kwargs)


def npabs(close: Series, offset: Int = None, **kwargs: DictLike) -> Series:
    """Absolute value"""
    return _transform(close, np.abs, "ABS", offset, kwargs)


def npround(close: Series, offset: Int = None, **kwargs: DictLike) -> Series:
    """The nearest integer, or the even one if both are as near"""
    return _transform(close, np.round, "ROUND", offset, kwargs)


def sin(close: Series, offset: Int = None, **kwargs: DictLike) -> Series:
    """Sine of an angle in radians"""
    return _transform(close, np.sin, "SIN", offset, kwargs)


def sinh(close: Series, offset: Int = None, **kwargs: DictLike) -> Series:
    """Hyperbolic sine"""
    return _transform(close, np.sinh, "SINH", offset, kwargs)


def sqrt(close: Series, offset: Int = None, **kwargs: DictLike) -> Series:
    """Square root"""
    return _transform(close, np.sqrt, "SQRT", offset, kwargs)


def tan(close: Series, offset: Int = None, **kwargs: DictLike) -> Series:
    """Tangent of an angle in radians"""
    return _transform(close, np.tan, "TAN", offset, kwargs)


def tanh(close: Series, offset: Int = None, **kwargs: DictLike) -> Series:
    """Hyperbolic tangent"""
    return _transform(close, np.tanh, "TANH", offset, kwargs)


def todeg(close: Series, offset: Int = None, **kwargs: DictLike) -> Series:
    """Radians to degrees"""
    return _transform(close, np.rad2deg, "TODEG", offset, kwargs)


def torad(close: Series, offset: Int = None, **kwargs: DictLike) -> Series:
    """Degrees to radians"""
    return _transform(close, np.deg2rad, "TORAD", offset, kwargs)


def trunc(close: Series, offset: Int = None, **kwargs: DictLike) -> Series:
    """The integer part of each value"""
    return _transform(close, np.trunc, "TRUNC", offset, kwargs)
