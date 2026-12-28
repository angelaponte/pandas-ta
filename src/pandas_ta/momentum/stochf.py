# -*- coding: utf-8 -*-
from functools import partial
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.ma import ma
from pandas_ta.utils import (
    v_mamode,
    v_offset,
    v_pos_default,
    v_series,
    v_talib
)
from pandas_ta.utils._arrays import divide, highest, lowest
from pandas_ta.utils._inputs import from_first



def stochf(
    high: Series, low: Series, close: Series,
    k: Int = None, d: Int = None,
    mamode: str = None, talib: bool = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Fast Stochastic

    This indicator, by George Lane in the 1950's, attempts to identify and
    quantify momentum like STOCH, but is more volatile.

    Sources:
        * [corporatefinanceinstitute](https://corporatefinanceinstitute.com/resources/knowledge/trading-investing/fast-stochastic-indicator/)
        * [sierrachart](https://www.sierrachart.com/index.php?page=doc/StudiesReference.php&ID=333&Name=KD_-_Fast)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        k (int): The Fast %K period. Default: ```14```
        d (int): The Slow %D period. Default: ```3```
        mamode (str): See ```help(ta.ma)```. Default: ```"sma"```
        talib (bool): If installed, use TA Lib for the averages.
            Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns
    """
    # Validate
    k = v_pos_default(k, 14)
    d = v_pos_default(d, 3)
    _length = k + d - 1
    high = v_series(high, _length)
    low = v_series(low, _length)
    close = v_series(close, _length)

    if high is None or low is None or close is None:
        return

    mamode = v_mamode(mamode, "sma")
    mode_tal = v_talib(talib)
    offset = v_offset(offset)

    # Calculate
    ll = lowest(low.to_numpy(), k)
    hh = highest(high.to_numpy(), k)

    # As in TA Lib, it is zero without any range
    stochf_k = 100 * divide(close.to_numpy() - ll, hh - ll, 0)
    stochf_k = Series(stochf_k, index=close.index)
    # TA Lib does not show the first line until there is a second one
    stochf_d = from_first(
        partial(ma, mamode), stochf_k, length=d, talib=mode_tal
    )
    if stochf_d is None:
        return  # Not enough data

    # Offset
    if offset != 0:
        stochf_k = stochf_k.shift(offset)
        stochf_d = stochf_d.shift(offset)

    # Fill
    if "fillna" in kwargs:
        stochf_k.fillna(kwargs["fillna"], inplace=True)
        stochf_d.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    _name = "STOCHF"
    _props = f"_{k}_{d}"
    stochf_k.name = f"{_name}k{_props}"
    stochf_d.name = f"{_name}d{_props}"
    stochf_k.category = stochf_d.category = "momentum"

    data = {stochf_k.name: stochf_k, stochf_d.name: stochf_d}
    df = DataFrame(data, index=close.index)
    if "fillna" in kwargs:
        df = df.fillna(kwargs["fillna"])
    df.name = f"{_name}{_props}"
    df.category = stochf_k.category

    return df
