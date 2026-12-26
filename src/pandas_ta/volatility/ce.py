# -*- coding: utf-8 -*-
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import v_pos_default, v_series
from pandas_ta.volatility.chandelier_exit import chandelier_exit



def ce(
    high: Series, low: Series, close: Series,
    length: Int = None, multiplier: IntFloat = None, mamode: str = None,
    talib: bool = None, drift: Int = None, offset: Int = None,
    **kwargs: DictLike
) -> DataFrame:
    """Chandelier Exit (one length)

    The two stops of ```chandelier_exit```, with the same length for the
    prices and for the ```atr```. It has the name, the default arguments and
    the columns that this indicator has in Pandas TA Classic.

    Sources:
        * [stockcharts](https://school.stockcharts.com/doku.php?id=technical_indicators:chandelier_exit)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```22```
        multiplier (float): Multiplier of the ```atr```. Default: ```3.0```
        mamode (str): See ```help(ta.ma)```. Default: ```"rma"```
        talib (bool): If installed, use TA Lib. Default: ```True```
        drift (int): Difference amount. Default: ```1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns

    See Also:
        ```chandelier_exit```
    """
    # Validate
    length = v_pos_default(length, 22)
    multiplier = v_pos_default(multiplier, 3.0)
    close = v_series(close, length + 1)

    if close is None:
        return

    # Calculate
    df = chandelier_exit(
        high, low, close, high_length=length, low_length=length,
        atr_length=length, multiplier=multiplier, mamode=mamode,
        talib=talib, drift=drift, offset=offset, **kwargs
    )
    if df is None:
        return

    # Name and Category
    df = df.iloc[:, :2]
    _props = f"_{length}_{multiplier}"
    df.columns = [f"CE_L{_props}", f"CE_S{_props}"]
    df.name = f"CE{_props}"
    df.category = "volatility"

    return df
