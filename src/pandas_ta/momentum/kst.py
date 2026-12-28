# -*- coding: utf-8 -*-
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.ma import ma
from pandas_ta.utils import (
    v_drift,
    v_mamode,
    v_offset,
    v_pos_default,
    v_series
)
from pandas_ta.utils._windows import rolling_sum
from .roc import roc



def kst(
    close: Series, signal: Int = None,
    roc1: Int = None, roc2: Int = None, roc3: Int = None, roc4: Int = None,
    sma1: Int = None, sma2: Int = None, sma3: Int = None, sma4: Int = None,
    drift: Int = None,
    offset: Int = None, *, mamode: str = None, signal_mamode: str = None,
    **kwargs: DictLike
) -> DataFrame:
    """'Know Sure Thing'

    This indicator, by Martin Pring, attempts to capture trends using a
    smoothed indicator of four different smoothed ROCs.

    Sources:
        * [incrediblecharts](https://www.incrediblecharts.com/indicators/kst.php)
        * [tradingview](https://www.tradingview.com/wiki/Know_Sure_Thing_(KST))

    Parameters:
        close (pd.Series): ```close``` Series
        roc1 (int): ROC 1 period. Default: ```10```
        roc2 (int): ROC 2 period. Default: ```15```
        roc3 (int): ROC 3 period. Default: ```20```
        roc4 (int): ROC 4 period. Default: ```30```
        sma1 (int): SMA 1 period. Default: ```10```
        sma2 (int): SMA 2 period. Default: ```10```
        sma3 (int): SMA 3 period. Default: ```10```
        sma4 (int): SMA 4 period. Default: ```15```
        signal (int): Signal period. Default: ```9```
        drift (int): No effect. Default: ```1```
        offset (int): Post shift. Default: ```0```
        mamode (str): Average of the ROCs. See ```help(ta.ma)```.
            Default: ```"sma"```
        signal_mamode (str): Average of the signal. Default: ```mamode```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns
    """
    # Validate
    roc1 = int(roc1) if roc1 and roc1 > 0 else 10
    roc2 = int(roc2) if roc2 and roc2 > 0 else 15
    roc3 = int(roc3) if roc3 and roc3 > 0 else 20
    roc4 = int(roc4) if roc4 and roc4 > 0 else 30

    sma1 = int(sma1) if sma1 and sma1 > 0 else 10
    sma2 = int(sma2) if sma2 and sma2 > 0 else 10
    sma3 = int(sma3) if sma3 and sma3 > 0 else 10
    sma4 = int(sma4) if sma4 and sma4 > 0 else 15

    signal = v_pos_default(signal, 9)
    _rmax = max(roc1, roc2, roc3, roc4)
    _smax = max(sma1, sma2, sma3, sma4)
    _length = _rmax + _smax
    close = v_series(close, _length)

    if close is None:
        return

    drift = v_drift(drift)
    offset = v_offset(offset)
    mamode = v_mamode(mamode, "sma")
    signal_mamode = v_mamode(signal_mamode, mamode)

    # Calculate
    def average(x, length, mode):
        return rolling_sum(x, length) / length if mode == "sma" \
            else ma(mode, x, length=length)

    rocmas = [
        average(roc(close, x), y, mamode) for x, y in
        [(roc1, sma1), (roc2, sma2), (roc3, sma3), (roc4, sma4)]
    ]
    if any(x is None for x in rocmas):
        return  # Not enough data

    kst = rocmas[0] + 2 * rocmas[1] + 3 * rocmas[2] + 4 * rocmas[3]
    kst_signal = average(kst, signal, signal_mamode)
    if kst_signal is None:
        return  # Not enough data

    # Offset
    if offset != 0:
        kst = kst.shift(offset)
        kst_signal = kst_signal.shift(offset)

    # Fill
    if "fillna" in kwargs:
        kst.fillna(kwargs["fillna"], inplace=True)
        kst_signal.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    kst.name = f"KST_{roc1}_{roc2}_{roc3}_{roc4}_{sma1}_{sma2}_{sma3}_{sma4}"
    kst_signal.name = f"KSTs_{signal}"
    kst.category = kst_signal.category = "momentum"

    data = {kst.name: kst, kst_signal.name: kst_signal}
    df = DataFrame(data, index=close.index)
    df.name = f"KST_{roc1}_{roc2}_{roc3}_{roc4}_{sma1}_{sma2}_{sma3}_{sma4}_{signal}"
    df.category = "momentum"

    return df
