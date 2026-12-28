# -*- coding: utf-8 -*-
from functools import partial
from inspect import Parameter, signature
from pandas import DataFrame, Series, isnull
from pandas.api.types import (
    is_bool_dtype,
    is_datetime64_any_dtype,
    is_numeric_dtype
)
from pandas_ta._typing import (
    Any,
    Callable,
    DictLike,
    Float,
    Int,
    IntFloat,
    List,
    MaybeSeriesFrame,
    Optional,
    SeriesFrame,
    Tuple,
    np_floating,
    np_integer
)

__all__ = [
    "v_ascending",
    "v_bool",
    "v_dataframe",
    "v_datetime_ordered",
    "v_drift",
    "v_float",
    "v_int",
    "v_list",
    "v_lowerbound",
    "v_mamode",
    "v_null",
    "v_offset",
    "v_percent",
    "v_pos_default",
    "v_scalar",
    "v_series",
    "v_str",
    "v_talib",
    "v_tradingview",
    "v_upperbound",
    "v_weight"
]


def v_ascending(var: bool) -> bool:
    """Returns True by default"""
    return partial(v_bool, default=True)(var=var)


def v_bool(var: bool, default: bool = True) -> bool:
    """Returns default=True if var is not a bool."""
    if isinstance(var, bool):
        return bool(var)
    return default


def v_dataframe(obj: MaybeSeriesFrame) -> None:
    if not isinstance(obj, (DataFrame, Series)):
        print("[X] Requires a Pandas Series or DataFrame.")


def v_datetime_ordered(df: SeriesFrame) -> bool:
    if df.shape[0] < 2:
        return False
    if is_datetime64_any_dtype(df.index):
        return bool(
            df.index.is_monotonic_increasing and df.index[0] < df.index[-1]
        )
    return False


def v_drift(var: Int) -> Int:
    """Defaults to 1. A negative one would compare with later bars."""
    return max(v_int(var, default=1), 1)


def v_float(
    var: IntFloat, default: IntFloat, ne: Optional[IntFloat] = 0.0
) -> Float:
    """Returns the default if var is not equal to the ne value."""
    _types = (float, int, np_floating, np_integer)
    if isinstance(ne, _types) and isinstance(var, _types):
        if float(var) != float(ne):
            return float(var)
    return float(default)


def v_int(var: Int, default: Int, ne: Optional[Int] = 0) -> Int:
    """Returns the default if var is not equal to the ne value."""
    if isinstance(var, int) and int(var) != int(ne):
        return int(var)
    if isinstance(var, np_integer) and var.item() != int(ne):
        return var.item()
    return int(default)


def v_list(var: List, default: List = []) -> List:
    """Returns [] if not a valid list"""
    if isinstance(var, list) and len(var) > 0:
        return var
    return default


def v_lowerbound(
    var: IntFloat, bound: IntFloat = 0,
    default: IntFloat = 0, strict: bool = True, complement: bool = False
) -> IntFloat:
    """Returns the default if var(iable) not greater(equal) than bound."""
    var_type = None
    if isinstance(var, (float, np_floating)): var_type = float
    if isinstance(var, (int, np_integer)): var_type = int

    if var_type is None:
        return default

    valid = False
    if strict:
        valid = var_type(var) > var_type(bound)
    else:
        valid = var_type(var) >= var_type(bound)

    if complement: valid = not valid

    if valid:
        return var_type(var)
    return default


def v_mamode(var: str, default: str) -> str: # Could be an alias.
    return v_str(var, default)


def v_null(var: IntFloat, default: IntFloat) -> IntFloat:
    """Returns the var if not null else returns the default"""
    return default if isnull(var) else var


def v_offset(var: Int) -> Int:
    """Defaults to 0"""
    return partial(v_int, default=0, ne=0)(var=var)


def v_percent(x: IntFloat) -> bool:
    if isinstance(x, (float, int, np_floating, np_integer)):
        return x is not None and 0 <= x <= 100
    return False


def v_periods(function: Callable) -> Callable:
    """A function that prepares the arguments of ```function```

    As a whole number, an argument between ```0``` and ```1``` would be ```0```.
    There is no period without bars, so it is replaced by the default. This is
    for the arguments with the type ```Int```, not for ```IntFloat```.
    """
    parameters = signature(function).parameters
    names = list(parameters)
    defaults = {
        x: p.default for x, p in parameters.items()
        if p.annotation == Int and p.default is not Parameter.empty
    }

    def value(name: str, x: Any) -> Any:
        if isinstance(x, (float, np_floating)) and 0 < x < 1 \
            and name in defaults:
            return defaults[name]
        return x

    def arguments(args: Tuple, kwargs: DictLike) -> Tuple[Tuple, DictLike]:
        if args:
            args = (
                *(value(x, y) for x, y in zip(names, args)), *args[len(names):]
            )
        return args, {x: value(x, y) for x, y in kwargs.items()}

    return arguments



def v_pos_default(
    var: IntFloat, default: IntFloat = 0, strict: bool = True, complement: bool = False
) -> IntFloat:
    return partial(v_lowerbound, bound=0) \
        (var=var, default=default, strict=strict, complement=complement)


def v_weight(var: IntFloat, default: IntFloat) -> IntFloat:
    """The weight of a value in an average: greater than ```0``` and not
    greater than ```1```, or the default"""
    weight = v_pos_default(var, default)
    return weight if weight <= 1 else default


def v_scalar(var: IntFloat, default: Optional[IntFloat] = 1) -> Float:
    """Returns the default if var is not an IntFloat."""
    if isinstance(var, (float, int, np_floating, np_integer)):
        return float(var)
    return float(default)


def v_series(series: Series, length: Optional[IntFloat] = 0) -> Optional[Series]:
    """Returns None if the series does not meet the required minimum length."""
    if series is not None and isinstance(series, Series):
        if series.size >= v_pos_default(length, 0):
            # Integer prices would truncate results and TA Lib only accepts
            # float64 values
            if is_numeric_dtype(series) and not is_bool_dtype(series) \
                and series.dtype != "float64":
                name, series = series.name, series.astype("float64")
                series.name = name
            return series
    return None


def v_str(var: str, default: str) -> str:
    """"Returns the default value if var is not a empty str"""
    if isinstance(var, str) and len(var) > 0:
        return f"{var}"
    return f"{default}"


def v_talib(var: bool) -> bool:
    """Returns True by default"""
    return partial(v_bool, default=True)(var=var)


def v_tradingview(var: bool) -> bool:
    """Returns True by default"""
    return partial(v_bool, default=True)(var=var)


def v_upperbound(
    var: IntFloat, bound: IntFloat = 0,
    default: IntFloat = 0, strict: bool = True
) -> IntFloat:
    """Returns the default if var(iable) not less(equal) than bound."""
    # The complement of "strictly greater than" is "less than or equal to"
    return partial(v_lowerbound, complement=True)\
        (var=var, bound=bound, default=default, strict=not strict)
