# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.overlap import linreg
from pandas_ta.utils import (
    v_bool,
    v_drift,
    v_mamode,
    v_offset,
    v_pos_default,
    v_scalar,
    v_series
)
from pandas_ta.utils._result import finish
from pandas_ta.volatility import rvi


def inertia(
    close: Series,
    high: Series = None,
    low: Series = None,
    length: Int = None,
    rvi_length: Int = None,
    scalar: IntFloat = None,
    refined: bool = None,
    thirds: bool = None,
    drift: Int = None,
    mamode: str = None,
    offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Inertia

    This indicator, by Donald Dorsey, is the _rvi_ smoothed by the Least Squares
    MA.

    Sources:
        * Donald Dorsey, "Refining the Relative Volatility Index", Stocks &
            Commodities V13:9, 1995
        * [sierrachart](https://www.sierrachart.com/index.php?page=doc/StudiesReference.php&ID=285&Name=Inertia)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        rvi_length (int): RVI period. Default: ```14```
        scalar (float): Scalar of the RVI. Default: ```100```
        refined (bool): Use 'refined' calculation. Default: ```False```
        thirds (bool): Use 'thirds' calculation. Default: ```False```
        mamode (str): See ```help(ta.ma)```. Default: ```"ema"```
        drift (int): Difference amount. Default: ```1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column

    Note:
        * Negative Inertia when less than 50.
        * Positive Inertia when greater than 50.
    """
    length = v_pos_default(length, 20)
    rvi_length = v_pos_default(rvi_length, 14)
    refined = v_bool(refined, False)
    thirds = v_bool(thirds, False) and not refined

    shorter, longer = sorted((length, rvi_length))
    minimum = 2 * longer - shorter // 2 - 1

    close = v_series(close, minimum)
    if close is None:
        return None
    if refined or thirds:
        high, low = v_series(high, minimum), v_series(low, minimum)
        if high is None or low is None:
            return None

    volatility = rvi(
        close, high=high, low=low, length=rvi_length,
        scalar=v_scalar(scalar, 100), refined=refined, thirds=thirds,
        mamode=v_mamode(mamode, "ema"), drift=v_drift(drift)
    )
    if volatility is None or volatility.isna().all():
        return None

    line_end = linreg(volatility, length=length)
    if line_end is None or line_end.isna().all():
        return None

    variant = "r" if refined else "t" if thirds else ""
    return finish(
        line_end, f"INERTIA{variant}_{length}_{rvi_length}", "momentum",
        close.index, v_offset(offset), kwargs
    )
