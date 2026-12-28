# -*- coding: utf-8 -*-
from numba import njit
from numpy import empty, isnan, nan
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.momentum import rsi
from pandas_ta.utils import (
    v_choice,
    v_lowerbound,
    v_mamode,
    v_offset,
    v_pos_default,
    v_series,
    v_talib
)
from pandas_ta.utils._result import finish
from pandas_ta.utils._windows import v_sizes
from pandas_ta.volatility import atr
from pandas_ta.volume.mfi import mfi


@njit(cache=True)
def _momentum_ratchet(strong, support, resistance):
    line = empty(strong.size)
    line[0] = nan
    limit = 0.0
    for t in range(1, strong.size):
        # A missing limit or level fails the comparison: the level stays.
        if strong[t]:
            level = support[t]
            if limit > level:
                level = limit
        else:
            level = resistance[t]
            if limit < level:
                level = limit
        line[t] = limit = level
    return line


def alphatrend(
    open_: Series, high: Series, low: Series, close: Series,
    volume: Series = None, src: str = None,
    length: Int = None, multiplier: IntFloat = None,
    threshold: IntFloat = None, lag: Int = None,
    mamode: str = None, talib: bool = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Alpha Trend

    This indicator attempts to filter sideways movement for accurate signals.

    Sources:
        * The idea is by the TradingView author KivancOzbilgic

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        volume (pd.Series): ```volume``` Series. With it, the momentum is the
            MFI, otherwise the RSI. Default: ```None```
        src (str): The price of the RSI: "open", "high", "low" or "close". It
            has no effect with ```volume```. Default: ```"close"```
        length (int): ATR, MFI, or RSI period. Default: ```14```
        multiplier (float): Trailing ATR multiple. Default: ```1```
        threshold (float): Momentum threshold. Default: ```50```
        lag (int): Lag period of main trend. Default: ```2```
        mamode (str): See ```help(ta.ma)```. Default: ```"sma"```
        talib (bool): If installed, use TA Lib. Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns
    """
    length = int(v_lowerbound(length, 1, 14, strict=False))
    lag = int(v_lowerbound(lag, 1, 2, strict=False))
    multiplier = v_pos_default(multiplier, 1)
    threshold = v_pos_default(threshold, 50)
    mamode = v_mamode(mamode, "sma")
    talib = v_talib(talib)
    offset = v_offset(offset)

    prices = {
        "open": v_series(open_, length),
        "high": v_series(high, length),
        "low": v_series(low, length),
        "close": v_series(close, length)
    }
    if any(price is None for price in prices.values()):
        return None
    high, low, close = prices["high"], prices["low"], prices["close"]

    if volume is None:
        source = prices[v_choice(src, "close", (*prices,))]
        momentum = rsi(close=source, length=length, talib=talib)
    else:
        volume = v_series(volume)
        if volume is None:
            return None
        momentum = mfi(
            high=high, low=low, close=close, volume=volume,
            length=length, talib=talib
        )
    if momentum is None:
        return None

    true_range = atr(
        high=high, low=low, close=close, length=length,
        mamode=mamode, talib=talib
    )
    if true_range is None or true_range.isna().all():
        return None

    distance = multiplier * true_range.to_numpy(dtype=float)
    strong = momentum.to_numpy(dtype=float) >= threshold
    support, resistance = low.to_numpy() - distance, high.to_numpy() + distance
    v_sizes(strong, support, resistance)
    line = _momentum_ratchet(strong, support, resistance)
    # The lagged column has values only if the line has some before the end.
    if isnan(line[:-lag]).all():
        return None

    params = f"{length}_{multiplier}_{threshold}"
    name = f"ALPHAT_{params}"
    data = {
        name: line,
        f"ALPHATl_{params}_{lag}": Series(line, index=high.index).shift(lag)
    }
    return finish(data, name, "trend", high.index, offset, kwargs)
