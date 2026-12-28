# -*- coding: utf-8 -*-
from functools import partial
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.ma import ma
from pandas_ta.utils import v_offset, v_pos_default, v_series
from pandas_ta.utils._inputs import from_first



TALIB_MATYPES = {
    0: "sma", 1: "ema", 2: "wma", 3: "dema", 4: "tema", 5: "trima", 8: "t3"
}


def _matype(matype):
    """The name of a moving average, or that of a TA Lib number"""
    if isinstance(matype, str) and matype.lower() in ma():
        return matype.lower()
    return TALIB_MATYPES.get(matype, "ema")


def _warm_up(x):
    return int(x.notna().to_numpy().argmax())


def macdext(
    close: Series,
    fast: Int = None, slow: Int = None, signal: Int = None,
    fastmatype: str = None, slowmatype: str = None, signalmatype: str = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """MACD with Selectable Moving Averages

    The ```macd``` with a moving average of choice for each of it's lines.

    Sources:
        * [TA Lib](https://ta-lib.org)

    Parameters:
        close (pd.Series): ```close``` Series
        fast (int): Fast period. Default: ```12```
        slow (int): Slow period. Default: ```26```
        signal (int): Signal period. Default: ```9```
        fastmatype (str): Moving average of the fast line: a name of
            ```ta.ma()``` or a TA Lib number (```0```: sma, ```1```: ema,
            ```2```: wma, ```3```: dema, ```4```: tema, ```5```: trima,
            ```8```: t3). All others, like ```6``` and ```7``` for KAMA and
            MAMA, are the default. Default: ```"ema"```
        slowmatype (str): Moving average of the slow line. Default:
            ```"ema"```
        signalmatype (str): Moving average of the signal line. Default:
            ```"ema"```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns
    """
    # Validate
    fast = v_pos_default(fast, 12)
    slow = v_pos_default(slow, 26)
    if slow < fast:
        fast, slow = slow, fast
    signal = v_pos_default(signal, 9)
    close = v_series(close, slow + signal)

    if close is None:
        return

    fastmatype = _matype(fastmatype)
    slowmatype = _matype(slowmatype)
    signalmatype = _matype(signalmatype)
    offset = v_offset(offset)

    # Calculate
    slow_ma = ma(slowmatype, close, length=slow)
    fast_ma = ma(fastmatype, close, length=fast)
    if slow_ma is None or fast_ma is None:
        return

    # As in TA Lib, both averages have their first value at the same bar
    delay = _warm_up(slow_ma) - _warm_up(fast_ma)
    if delay > 0:
        late = close.notna().cumsum() > delay
        fast_ma = from_first(
            partial(ma, fastmatype), close.where(late), length=fast
        )
        if fast_ma is None:
            return  # Not enough data

    macd = fast_ma - slow_ma
    signalma = from_first(partial(ma, signalmatype), macd, length=signal)
    if signalma is None:
        return  # Not enough data
    histogram = macd - signalma

    _props = f"_{fast}_{slow}_{signal}"
    _types = (fastmatype, slowmatype, signalmatype)
    if _types != ("ema", "ema", "ema"):
        _props += f"_{'_'.join(_types)}"

    df = DataFrame({
        f"MACDEXT{_props}": macd,
        f"MACDEXTs{_props}": signalma,
        f"MACDEXTh{_props}": histogram
    }, index=close.index)

    # Offset
    if offset != 0:
        df = df.shift(offset)

    # Fill
    if "fillna" in kwargs:
        df.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    df.name = f"MACDEXT{_props}"
    df.category = "momentum"

    return df
