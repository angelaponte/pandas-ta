# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.ma import ma
from pandas_ta.statistics import stdev
from pandas_ta.utils import (
    v_bool,
    v_drift,
    v_lowerbound,
    v_mamode,
    v_offset,
    v_pos_default,
    v_series
)
from pandas_ta.utils._result import finish


def _upward_share(
    price: Series, length: Int, std_length: Int, mamode: str, drift: Int
) -> Series | None:
    """Share, 0 to 1, of the averaged deviation that belongs to rising bars."""
    deviation = stdev(price, std_length)
    if deviation is None:
        return None

    change = price.diff(drift)
    unknown = deviation.isna()
    rising = ma(mamode, deviation.where(unknown | (change > 0), 0.0), length=length)
    falling = ma(mamode, deviation.where(unknown | (change < 0), 0.0), length=length)
    if rising is None or falling is None:
        return None
    return rising / (rising + falling)


def rvi(
    close: Series,
    high: Series = None,
    low: Series = None,
    length: Int = None,
    scalar: IntFloat = None,
    refined: bool = None,
    thirds: bool = None,
    mamode: str = None,
    drift: Int = None,
    offset: Int = None,
    *, std_length: Int = None,
    **kwargs: DictLike
) -> Series:
    """Relative Volatility Index

    This indicator attempts to quantify volatility using standard deviation.

    Sources:
        * Donald Dorsey, "The Relative Volatility Index", Stocks & Commodities
            V11:6, 1993
        * [motivewave](https://www.motivewave.com/studies/relative_volatility_index.htm)
        * [tradingview](https://www.tradingview.com/support/solutions/43000594684-relative-volatility-index/)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```14```
        scalar (float): Bands scalar. Default: ```100```
        refined (bool): Use 'refined' calculation which is the average of
            RVI(high) and RVI(low) instead of RVI(close). Default: ```False```
        thirds (bool): Average of ```high```, ```low``` and ```close```.
            Default: ```False```
        mamode (str): See ```help(ta.ma)```. Default: ```"ema"```
        drift (int): Difference amount. Default: ```1```
        offset (int): Post shift. Default: ```0```
        std_length (int): Period of the standard deviation. TA Lib uses
            ```10```, and ```mamode="rma"```. Default: ```length```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    length = v_pos_default(length, 14)
    std_length = v_lowerbound(std_length, 1, length)
    scalar = v_pos_default(scalar, 100)
    mamode = v_mamode(mamode, "ema")
    drift = v_drift(drift)
    offset = v_offset(offset)

    # Required in every variant, although "refined" does not use its values.
    close = v_series(close, length + 2)
    if close is None:
        return None

    if v_bool(refined, False):
        variant, prices = "r", (high, low)
    elif v_bool(thirds, False):
        variant, prices = "t", (high, low, close)
    else:
        variant, prices = "", (close,)

    total = 0.0
    for price in prices:
        price = v_series(price, length + 2)
        if price is None:
            return None
        share = _upward_share(price, length, std_length, mamode, drift)
        if share is None:
            return None
        total = total + share

    result = scalar * total / len(prices)
    if result.isna().all():
        return None

    name = f"RVI{variant}_{length}"
    if std_length != length:
        name += f"_{std_length}"
    return finish(result, name, "volatility", result.index, offset, kwargs)
