# -*- coding: utf-8 -*-
from functools import partial
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int, Union
from pandas_ta.ma import ma
from pandas_ta.utils import v_mamode, v_offset, v_pos_default, v_series
from pandas_ta.utils._inputs import from_first



TALIB_MATYPES = {
    0: "sma", 1: "ema", 2: "wma", 3: "dema", 4: "tema", 5: "trima", 8: "t3"
}


def _average(mamode: Union[str, Int]) -> str:
    """The name of a moving average, or that of a TA Lib number"""
    if isinstance(mamode, int):
        mamode = TALIB_MATYPES.get(mamode, str(mamode))
    return v_mamode(mamode, "ema")


def _warm_up(x):
    return int(x.notna().to_numpy().argmax())


def macdext(
    close: Series,
    fast: Int = None, slow: Int = None, signal: Int = None,
    fast_mamode: Union[str, Int] = None, slow_mamode: Union[str, Int] = None,
    signal_mamode: Union[str, Int] = None,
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
        fast_mamode (str): Moving average of the fast line: a name of
            ```ta.ma()``` or a TA Lib number (```0```: sma, ```1```: ema,
            ```2```: wma, ```3```: dema, ```4```: tema, ```5```: trima,
            ```8```: t3). All others, like ```6``` and ```7``` for KAMA and
            MAMA, are the default. Default: ```"ema"```
        slow_mamode (str): Moving average of the slow line. Default:
            ```"ema"```
        signal_mamode (str): Moving average of the signal line. Default:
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

    fast_mamode = _average(fast_mamode)
    slow_mamode = _average(slow_mamode)
    signal_mamode = _average(signal_mamode)
    offset = v_offset(offset)

    # Calculate
    slow_ma = ma(slow_mamode, close, length=slow)
    fast_ma = ma(fast_mamode, close, length=fast)
    if slow_ma is None or fast_ma is None:
        return

    # As in TA Lib, both averages have their first value at the same bar
    delay = _warm_up(slow_ma) - _warm_up(fast_ma)
    if delay > 0:
        late = close.notna().cumsum() > delay
        fast_ma = from_first(
            partial(ma, fast_mamode), close.where(late), length=fast
        )
        if fast_ma is None:
            return  # Not enough data

    macd = fast_ma - slow_ma
    signalma = from_first(partial(ma, signal_mamode), macd, length=signal)
    if signalma is None:
        return  # Not enough data
    histogram = macd - signalma

    _props = f"_{fast}_{slow}_{signal}"
    _types = (fast_mamode, slow_mamode, signal_mamode)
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
