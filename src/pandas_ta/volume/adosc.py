# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.overlap import ema
from pandas_ta.utils import v_offset, v_pos_default, v_series, v_talib
from pandas_ta.utils._inputs import has_talib
from pandas_ta.volume import ad



def adosc(
    high: Series, low: Series, close: Series, volume: Series,
    open_: Series = None, fast: Int = None, slow: Int = None,
    talib: bool = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Accumulation/Distribution Oscillator

    This indicator is an AD oscillator. It is interpreted similarly
    to MACD and APO.

    Sources:
        * [investopedia](https://www.investopedia.com/articles/active-trading/031914/understanding-chaikin-oscillator.asp)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        open_ (pd.Series): ```open``` Series
        volume (pd.Series): ```volume``` Series
        fast (int): Fast MA period. Default: ```3```
        slow (int): Slow MA period. Default: ```10```
        talib (bool): If installed, use TA Lib. Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        presma (bool): Start both averages with an SMA, and not with the first
            value like TA Lib. Default: ```False```
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column

    Note:
         Also known as Chaikin Oscillator
    """
    # Validate
    fast = v_pos_default(fast, 3)
    slow = v_pos_default(slow, 10)
    _length = max(fast, slow)
    high = v_series(high, _length)
    low = v_series(low, _length)
    close = v_series(close, _length)
    volume = v_series(volume, _length)

    if high is None or low is None or close is None or volume is None:
        return

    mode_tal = v_talib(talib)
    offset = v_offset(offset)

    # fillna is only applied to the final result
    _kwargs = {k: v for k, v in kwargs.items() if k not in ["fillna", "length"]}
    presma = _kwargs.setdefault("presma", False)

    # Calculate
    if has_talib(
        mode_tal, high, low, close, volume, period=min(fast, slow)
    ) and open_ is None and not presma:
        from talib import ADOSC
        adosc = ADOSC(high, low, close, volume, fast, slow)
    else:
        ad_ = ad(
            high=high, low=low, close=close, volume=volume,
            open_=open_, talib=mode_tal
        )
        fast_ad = ema(close=ad_, length=fast, **_kwargs, talib=mode_tal)
        slow_ad = ema(close=ad_, length=slow, **_kwargs, talib=mode_tal)
        adosc = fast_ad - slow_ad
        # Hidden until it has as many values as the slow average
        adosc = adosc.where(ad_.notna().cumsum() >= _length)

    # Offset
    if offset != 0:
        adosc = adosc.shift(offset)

    # Fill
    if "fillna" in kwargs:
        adosc.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    adosc.name = f"ADOSC_{fast}_{slow}"
    adosc.category = "volume"

    return adosc
