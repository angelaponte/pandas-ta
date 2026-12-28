# -*- coding: utf-8 -*-
"""Default settings: those of Pandas TA or those of Pandas TA Classic

Some indicators of the ```pandas-ta-classic``` fork have other default
arguments, results or column names. They are only used if they are selected:

* For everything: ```ta.set_defaults("classic")```
* For a DataFrame: ```df.ta.defaults = "classic"```
* For one call: ```ta.ssf(df.close, defaults="classic")```

Some defaults of Pandas TA Classic use later bars, so they are not suitable for
backtesting: ```dpo```, ```ichimoku```, ```ifisher```, ```tos_stdevall```,
```zigzag``` and the trades of ```tsignals``` and ```xsignals```.

The names of the columns are independent of this setting when they are read:
```df.ta["LINREGm_14"]``` and ```df.ta["LRm_14"]``` find the same column.
"""
import re
import sys
from contextvars import ContextVar
from functools import wraps
from inspect import Parameter, signature
from math import pi, sqrt

from pandas import DataFrame, Series
from pandas_ta._polars import call, is_polars
from pandas_ta._typing import Any, Callable, Dict, List, Tuple
from pandas_ta.utils._inputs import (
    align,
    finite_values,
    has_argument,
    plain_numbers,
    v_arguments
)
from pandas_ta.utils._validate import v_periods

__all__ = ["DEFAULTS", "get_defaults", "set_defaults"]


# The available settings. The first one is used unless another is selected.
DEFAULTS: Tuple[str, ...] = ("pandas-ta", "classic")

_selected: str = DEFAULTS[0]

# Indicators use other indicators. Only the one that was called by the user
# has to use the selected defaults.
_active: ContextVar[bool] = ContextVar("pandas_ta_defaults", default=False)



def v_defaults(name: str) -> str:
    """The setting, or a ```ValueError``` if there is none with that name"""
    if isinstance(name, str) and name.lower() in DEFAULTS:
        return name.lower()
    raise ValueError(
        f"[X] defaults must be one of {', '.join(DEFAULTS)}, not {name!r}"
    )


def get_defaults() -> str:
    """Get Defaults

    Returns:
        (str): The selected default settings: ```"pandas-ta"``` or
            ```"classic"```
    """
    return _selected


def set_defaults(name: str = DEFAULTS[0]) -> None:
    """Set Defaults

    Selects the default arguments and column names of all the indicators.
    Arguments that are given always have priority.

    Parameters:
        name (str): ```"pandas-ta"``` or ```"classic"```, those of the
            ```pandas-ta-classic``` package. Default: ```"pandas-ta"```

    Example:
        ```py
        ta.set_defaults("classic")
        ta.alma(df.close)  # length=10 instead of 9
        ta.set_defaults()  # Back to normal
        ```

    Note:
        Use keyword arguments. The order of the arguments is always the one
        documented here, and it is different in ```pandas-ta-classic``` for
        some indicators.
    """
    global _selected
    _selected = v_defaults(name)


# Other names of arguments, like the ones of Pandas TA Classic and those of
# versions before 0.6.5. They are always accepted.
_ARGUMENTS: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "adx": {"lensig": ("signal",), "signal_length": ("signal",)},
    "adxr": {"lensig": ("signal",), "signal_length": ("signal",)},
    "alma": {"distribution_offset": ("dist_offset",)},
    "atrstop": {"scalar": ("multiplier",)},
    "atrts": {"k": ("multiplier",)},
    "bbands": {"std": ("lower_std", "upper_std")},
    "chart_duck_head": {"mid": ("medium",)},
    "crsi": {
        "length": ("rsi_length",), "rsi": ("rsi_length",),
        "streak": ("streak_length",), "rank": ("rank_length",)
    },
    "cusum": {"mult": ("std",)},
    "cycle_rsi": {"low": ("fast",), "high": ("slow",)},
    "decay": {"kind": ("mode",)},
    "ehlers_stoch": {"low": ("fast",), "high": ("slow",)},
    "hurst_cycle": {"low": ("fast",), "high": ("slow",)},
    "hwc": {"channel_eval": ("channels",), "scalar": ("multiplier",)},
    "kase_devstop": {"mult": ("std",)},
    "kc": {"scalar": ("multiplier",)},
    "kcp": {"scalar": ("multiplier",)},
    "kvo": {"length_sig": ("signal",)},
    "linreg_channel": {"mult": ("std",)},
    "macdext": {
        "fastmatype": ("fast_mamode",), "slowmatype": ("slow_mamode",),
        "signalmatype": ("signal_mamode",)
    },
    "mavp": {"minperiod": ("min_length",), "maxperiod": ("max_length",)},
    "median_channel": {"mult": ("std",)},
    "msw": {"period": ("length",)},
    "sarext": {
        "accelerationinitlong": ("af0_long",),
        "accelerationlong": ("af_long",),
        "accelerationmaxlong": ("max_af_long",),
        "accelerationinitshort": ("af0_short",),
        "accelerationshort": ("af_short",),
        "accelerationmaxshort": ("max_af_short",),
    },
    "rmi": {"momentum": ("mom_length",)},
    "starc": {"scalar": ("multiplier",)},
    "stc": {"tclength": ("tc_length",)},
    "stochf": {"fastk": ("k",), "fastd": ("d",)},
    "supertrend": {"mamode": ("atr_mamode",), "period": ("length",)},
    "tmo": {
        "compute_momentum": ("momentum",), "normalize_signal": ("normalize",)
    },
    "tsignals": {"trend_offset": ("trade_offset",)},
    "vp": {"sort_close": ("sort",)},
    "vstop": {"scalar": ("multiplier",)},
    "wavetrend": {"average": ("ma_length",), "channel": ("length",)},
    "xsignals": {"signal": ("source",), "trend_offset": ("trade_offset",)},
    **{x: {"mult": ("multiplier",)} for x in (
        "apz", "atr_bands", "atr_ratchet", "hurst_bands", "hurst_channel",
        "safezone", "stderr_bands", "trend_detect", "volty_stop", "yoyo"
    )},
}

# Default arguments of Pandas TA Classic where they are different. A function
# receives the arguments that are already known.
_CLASSIC: Dict[str, Dict[str, Any]] = {
    "adx": {"adxr": False},
    "alma": {"length": 10, "floor": False},
    "bbands": {"upper_std": lambda known: known.get("lower_std")},
    "cdl_inside": {"signed": True},
    "cdl_pattern": {"signed": True},
    "cksp": {"tvmode": True},
    "decay": {"length": 5},
    "dpo": {"centered": True},
    "hilo": {"hold": False},
    "hwc": {"channels": False},
    "ichimoku": {
        "displacement": lambda known: known.get("kijun") or 26,
        "append_span": False,
        "include_chikou": True
    },
    "ifisher": {"lookahead": True},
    "macdfix": {"exact": False},
    "midpoint": {"length": 2},
    "midprice": {"length": 2},
    "nvi": {"compound": True},
    "pvi": {"initial": 1000, "average": False},
    "qqe": {"bands": True},
    "rvgi": {"histogram": True},
    "ssf": {"length": 10, "average": False, "pi": pi, "sqrt2": sqrt(2)},
    "stdev": {"ddof": 0},
    "stoch": {"histogram": False},
    "stochf": {"k": 5},
    "tos_stdevall": {"lookahead": True},
    "tsignals": {"trade_offset": 0},
    "variance": {"ddof": 0},
    "vwmacd": {"mamode": "vwma"},
    "xsignals": {"trade_offset": 0},
    "zigzag": {"backtest": False},
    "zscore": {"ddof": 1},
}


# Column names: (Pandas TA, Pandas TA Classic). Only of the same quantity.
_N = r"(\d+)"
_F = r"(\d+(?:\.\d+)?)"
_COLUMNS: List[Tuple[str, str, str, str]] = [
    # pattern of ours, classic name, pattern of classic, our name
    (rf"BB([LMUBP])_{_N}_{_F}_\3", r"BB\1_\2_\3",
     rf"BB([LMUBP])_{_N}_{_F}", r"BB\1_\2_\3_\3"),
    (r"HT_TL", r"HT_TRENDLINE", r"HT_TRENDLINE", r"HT_TL"),
    (rf"LINREG([abmr]?)_{_N}", r"LR\1_\2",
     rf"LR([abmr]?)_{_N}", r"LINREG\1_\2"),
    (rf"ATR([a-z]+)p_{_N}", r"ATR\1_\2p", rf"ATR([a-z]+)_{_N}p", r"ATR\1p_\2"),
    (rf"SMI([so]?)_{_N}_{_N}_{_N}_1\.0", r"SMI\1_\2_\3_\4",
     rf"SMI([so]?)_{_N}_{_N}_{_N}", r"SMI\1_\2_\3_\4_1.0"),
    (rf"JMA_{_N}_(-?\d+)\.0", r"JMA_\1_\2", rf"JMA_{_N}_(-?\d+)", r"JMA_\1_\2.0"),
    (rf"CHOP(ln)?_{_N}_{_N}_(\d+)\.0", r"CHOP\1_\2_\3_\4",
     rf"CHOP(ln)?_{_N}_{_N}_(\d+)", r"CHOP\1_\2_\3_\4.0"),
    (r"LRSI_0\.5", r"LRSI_14", r"LRSI_14", r"LRSI_0.5"),
    (r"SQZPRO(.*)_20_2\.0_20_2\.0_1\.5_1\.0", r"SQZPRO\1_20_2.0_20_2_1.5_1",
     r"SQZPRO(.*)_20_2\.0_20_2_1\.5_1", r"SQZPRO\1_20_2.0_20_2.0_1.5_1.0"),
    (r"HW(M|L|U|W|PCT)_1", r"HW\1", r"HW(M|L|U|W|PCT)", r"HW\1_1"),
]


def _translate(name: str, pattern: int) -> str:
    for columns in _COLUMNS:
        match = re.fullmatch(columns[pattern], name)
        if match:
            return match.expand(columns[pattern + 1])
    return name


def classic_name(name: str) -> str:
    """The name of a column in Pandas TA Classic"""
    return _translate(name, 0) if isinstance(name, str) else name


def pandas_ta_name(name: str) -> str:
    """The name here of a column of Pandas TA Classic"""
    return _translate(name, 2) if isinstance(name, str) else name


def other_name(name: str) -> str:
    """The other name of a column, or None if both packages use the same"""
    for translate in (classic_name, pandas_ta_name):
        other = translate(name)
        if other != name:
            return other


def _rename(result: Any, rename: Callable) -> Any:
    if isinstance(result, tuple):
        return tuple(_rename(x, rename) for x in result)
    if isinstance(result, DataFrame):
        name, category = getattr(result, "name", None), getattr(result, "category", None)
        result.columns = [rename(x) for x in result.columns]
        result.name, result.category = name, category
    elif isinstance(result, Series):
        result.name = rename(result.name)
    return result


def _with_arguments(
    kwargs: Dict[str, Any], aliases: Dict[str, Tuple[str, ...]]
) -> None:
    """Replaces the names in ```aliases```. The normal names have priority."""
    for alias, names in aliases.items():
        if alias in kwargs:
            value = kwargs.pop(alias)
            for name in names:
                if kwargs.get(name) is None:
                    kwargs[name] = value


def rename_arguments(function: str, kwargs: Dict[str, Any]) -> None:
    """Replaces the other names of the arguments of an indicator"""
    _with_arguments(kwargs, _ARGUMENTS.get(function, {}))


def with_defaults(function: Callable) -> Callable:
    """Adds the ```defaults``` argument to an indicator

    It also applies the rules that all functions have in common, see
    ```v_arguments()```, ```align()``` and ```finite_values()```. An
    indicator that uses another one calls it without them.
    """
    name = function.__name__
    parameters = signature(function).parameters
    periods, arguments = v_periods(function), v_arguments(function)
    keywords = [
        x for x, p in parameters.items() if p.kind is Parameter.VAR_KEYWORD
    ]
    aliases = {
        k: v for k, v in _ARGUMENTS.get(name, {}).items() if k not in parameters
    }

    @wraps(function)
    def indicator(*args, **kwargs):
        nested = _active.get()
        if nested:
            args, kwargs = periods(args, kwargs)
        elif is_polars(args, kwargs):
            return call(indicator, args, kwargs)
        else:
            args, kwargs = plain_numbers(args, kwargs)
            _with_arguments(kwargs, aliases)
            args, kwargs = align(*arguments(args, kwargs))
            args, kwargs = finite_values(args, kwargs)

        defaults = kwargs.pop("defaults", None)
        if defaults is not None:
            defaults = v_defaults(defaults)
        elif nested:
            defaults = DEFAULTS[0]
        else:
            defaults = _selected

        token = _active.set(True)
        try:
            if defaults == DEFAULTS[0]:
                _with_arguments(kwargs, aliases)
                return function(*args, **kwargs)

            known = signature(function).bind_partial(*args, **kwargs).arguments
            for x in keywords:
                known.update(known.pop(x, {}))
            _with_arguments(known, aliases)
            for key, value in _CLASSIC.get(name, {}).items():
                if known.get(key) is None:
                    known[key] = value(known) if callable(value) else value
            result = _rename(function(**known), classic_name)
            if name == "hwc" and result is not None:
                first = ["HWM", "HWU", "HWL"]
                rest = [x for x in result.columns if x not in first]
                if len(first) + len(rest) == result.shape[1]:
                    result = result[first + rest]
            if name == "pvi":
                length = known.get("length") or 1
                result = _rename(
                    result, lambda x: f"PVI_{length}" if x == "PVI" else x
                )
            return result
        finally:
            _active.reset(token)

    indicator.has_defaults = indicator.has_polars = True
    return indicator


def accepts(function: Callable, name: str) -> bool:
    """Whether an indicator uses an argument with that name. That is always the
    case for a function that is not one of the library."""
    if not hasattr(function, "has_defaults"):
        return True
    return has_argument(function.__wrapped__, name) \
        or name in _ARGUMENTS.get(function.__name__, {})


def install(package: Any, categories: List[str]) -> None:
    """Replaces the indicators of the categories by those with the
    ```defaults``` argument, in every module where a user can find them."""
    names = {x: getattr(package, x).__all__ for x in categories}
    names["utils"] = [
        "above", "above_value", "below", "below_value", "cross", "cross_value",
        "cube", "ifisher", "percent_rank", "remap", "signals", "tsignals",
        "xsignals"
    ]
    for category in names:
        module = getattr(package, category)
        for name in names[category]:
            function = getattr(module, name)
            if not callable(function) or hasattr(function, "has_defaults"):
                continue
            indicator = with_defaults(function)
            source = sys.modules[function.__module__]
            for place in (source, module, package):
                for x, y in list(vars(place).items()):
                    if y is function:
                        setattr(place, x, indicator)
