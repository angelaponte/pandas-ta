# -*- coding: utf-8 -*-
from numpy import nan
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.momentum.macd import macd
from pandas_ta.utils import v_bool, v_offset, v_pos_default, v_series



def _ema(x, length, delay, alpha):
    """The ema of a smoothing factor. It starts with the average of the first
    ```length``` values after a ```delay```."""
    x = x.copy()
    first = int(x.notna().to_numpy().argmax()) + delay
    start = first + length - 1
    seed = x.iloc[first:start + 1].mean()
    x.iloc[:start] = nan
    if start < x.size:
        x.iloc[start] = seed
    return x.ewm(alpha=alpha, adjust=False).mean()


def macdfix(
    close: Series,
    signal: Int = None, exact: bool = None, offset: Int = None,
    **kwargs: DictLike
) -> DataFrame:
    """MACD Fix 12/26

    The ```macd``` with the original smoothing factors of Gerald Appel, ```0.15```
    and ```0.075```. They are close to those of 12 and 26 periods.

    Sources:
        * [TA Lib](https://ta-lib.org)

    Parameters:
        close (pd.Series): ```close``` Series
        signal (int): Signal period. Default: ```9```
        exact (bool): If ```False```, it uses the factors of 12 and 26
            periods, like ```macd```. Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns
    """
    # Validate
    signal = v_pos_default(signal, 9)
    close = v_series(close, 25 + signal)

    if close is None:
        return

    exact = v_bool(exact, True)
    offset = v_offset(offset)

    # Calculate
    if exact:
        fast_ma = _ema(close, 12, 14, 0.15)
        slow_ma = _ema(close, 26, 0, 0.075)
        macd_ = fast_ma - slow_ma
        signalma = _ema(macd_, signal, 0, 2 / (signal + 1))
        histogram = macd_ - signalma
    else:
        df = macd(close, fast=12, slow=26, signal=signal)
        macd_, histogram, signalma = (df.iloc[:, i] for i in range(3))

    _props = f"_{signal}_{signal}"

    df = DataFrame({
        f"MACDFIX{_props}": macd_,
        f"MACDFIXh{_props}": histogram,
        f"MACDFIXs{_props}": signalma
    }, index=close.index)

    # Offset
    if offset != 0:
        df = df.shift(offset)

    # Fill
    if "fillna" in kwargs:
        df.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    df.name = f"MACDFIX_{signal}"
    df.category = "momentum"

    return df
