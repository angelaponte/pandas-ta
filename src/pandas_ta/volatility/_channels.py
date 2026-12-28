# -*- coding: utf-8 -*-
"""Volatility indicators: bands around an average, and volatility ratios."""
from math import isqrt

import numpy as np
from numpy import isnan, nan
from pandas import DataFrame, Series

from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import v_lowerbound, v_mamode, v_pos_default
from pandas_ta.utils._arrays import (
    deviation, divide, ema, shift, sma, v_arrays
)
from pandas_ta.utils._result import finish

__all__ = [
    "apz", "gkyz", "hurst_bands", "kcp", "madr", "offset_hv", "pbands"
]


def apz(
    high: Series, low: Series, close: Series, length: Int = None,
    multiplier: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Adaptive Price Zone

    Bands around a fast, twice smoothed average, at a distance that follows
    the range of the bars. In a market without a trend, a price outside of the
    bands often turns back.

    Sources:
        * Lee Leibfarth, "Trading With An Adaptive Price Zone",
          Stocks & Commodities, September 2006

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period; the averages use its square root.
            Default: ```20```
        multiplier (float): Average ranges to the bands. Default: ```2.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns: lower band, middle, upper band
    """
    # Validate
    length = int(v_lowerbound(length, 1, 20, strict=False))
    multiplier = float(v_pos_default(multiplier, 2.0))
    root = isqrt(length - 1) + 1  # The square root, rounded up
    arrays = v_arrays(2 * root - 1, high, low, close)
    if arrays is None:
        return
    h, l, c = arrays

    # Calculate
    middle = ema(ema(c, root), root)
    distance = multiplier * ema(ema(h - l, root), root)

    # Offset, Fill, Name and Category
    _props = f"_{length}_{multiplier}"
    data = {
        f"APZl{_props}": middle - distance,
        f"APZm{_props}": middle,
        f"APZu{_props}": middle + distance
    }
    return finish(
        data, f"APZ{_props}", "volatility", high.index, offset, kwargs
    )


def gkyz(
    open_: Series, high: Series, low: Series, close: Series,
    length: Int = None, annualization: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Garman-Klass-Yang-Zhang Volatility

    The yearly volatility in percent, estimated from the whole bar and from
    the gap to the bar before. It needs less bars than the volatility of the
    closes for the same precision.

    Sources:
        * Dennis Yang and Qiang Zhang, "Drift-Independent Volatility
          Estimation", 2000

    See Also:
        ```garman_klass```, ```yang_zhang```

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        annualization (float): Bars of a year. Default: ```252```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = int(v_lowerbound(length, 1, 20, strict=False))
    annualization = v_pos_default(annualization, 252)
    arrays = v_arrays(length + 1, open_, high, low, close)
    if arrays is None:
        return

    # Calculate
    o, h, l, c = (_log(x) for x in arrays)
    variance = (
        (o - shift(c)) ** 2 + (h - l) ** 2 / 2
        - (2 * np.log(2) - 1) * (c - o) ** 2
    )
    mean = np.maximum(sma(variance, length), 0)
    result = 100 * np.sqrt(annualization * mean)

    # Offset, Fill, Name and Category
    return finish(
        result, f"GKYZ_{length}", "volatility", open_.index, offset, kwargs
    )


def _log(x):
    """The logarithm, missing where x is not positive."""
    return np.log(np.where(x > 0, x, nan))


def hurst_bands(
    close: Series, length: Int = None, hurst_length: Int = None,
    multiplier: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Hurst Exponent Bands

    Bands at the distance that the price usually moves within the period,
    which grows with the time to the power of the Hurst exponent. They are
    wide if the price has a trend, and narrow if it returns to its mean.

    Sources:
        * Benoit Mandelbrot, the scaling of prices with the Hurst exponent

    See Also:
        ```hurst```, ```hurst_channel```

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Period of the bands, at least 2. Default: ```20```
        hurst_length (int): Period of the Hurst exponent and of the
            volatility, at least 16. Default: ```100```
        multiplier (float): Multiplier of the distance. Default: ```1.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns: lower band, middle, upper band
    """
    # Validate
    length = int(v_lowerbound(length, 2, 20, strict=False))
    # hurst() takes its default instead of a shorter period
    hurst_length = int(v_lowerbound(hurst_length, 16, 100, strict=False))
    multiplier = float(v_pos_default(multiplier, 1.0))
    arrays = v_arrays(max(length, hurst_length) + 1, close)
    if arrays is None:
        return
    c, = arrays

    # Calculate
    from pandas_ta.statistics import hurst

    exponent = hurst(Series(c), length=hurst_length)
    if exponent is None:
        return
    exponent = np.clip(exponent.iloc[:, 0].to_numpy(), 0, 1)
    log_close = _log(c)
    spread = deviation(log_close - shift(log_close), hurst_length, ddof=1)
    middle = sma(c, length)
    distance = multiplier * middle * spread * length ** exponent

    # Offset, Fill, Name and Category
    _props = f"_{length}_{hurst_length}_{multiplier}"
    data = {
        f"HBANDl{_props}": middle - distance,
        f"HBANDm{_props}": middle,
        f"HBANDu{_props}": middle + distance
    }
    return finish(
        data, f"HBAND{_props}", "volatility", close.index, offset, kwargs
    )


def kcp(
    high: Series, low: Series, close: Series, length: Int = None,
    multiplier: IntFloat = None, mamode: str = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Keltner Channel Position

    Where the close is in its Keltner Channel: 1 at the upper band, 0 in the
    middle and -1 at the lower band. Values beyond 1 or -1 are outside of the
    channel.

    See Also:
        ```kc```

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        multiplier (float): Average ranges to the bands. Default: ```2.0```
        mamode (str): The moving average, see ```help(ta.ma)```.
            Default: ```"ema"```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = int(v_lowerbound(length, 1, 20, strict=False))
    multiplier = float(v_pos_default(multiplier, 2.0))
    mamode = v_mamode(mamode, "ema")
    arrays = v_arrays(length + 1, high, low, close)
    if arrays is None:
        return

    # Calculate
    from pandas_ta.volatility import kc

    # A missing bar would erase all later results of kc
    valid = ~isnan(sum(arrays))
    h, l, c = (Series(x[valid]) for x in arrays)
    channel = kc(h, l, c, length, multiplier, mamode=mamode, talib=False)
    if channel is None:
        return
    lower, middle, upper = channel.to_numpy().T
    result = np.full(valid.size, nan)
    width = (upper - lower) / 2
    # Rounding errors are not a channel
    width[width <= 1e-12 * np.abs(middle)] = 0.0
    result[valid] = divide(c.to_numpy() - middle, width, 0)

    # Offset, Fill, Name and Category
    return finish(
        result, f"KCP_{length}_{multiplier}", "volatility", high.index, offset,
        kwargs
    )


def madr(
    close: Series, length: Int = None, std: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Moving Average Deviation Rate

    The distance of the close from its average in percent, with bands from its
    own standard deviation. Outside of the bands, the price is unusually far
    from its average.

    See Also:
        ```bias```

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Period of the average; the bands use twice as many
            bars. Default: ```21```
        std (float): Standard deviations to the bands. Default: ```2.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 4 columns: rate, lower band, middle, upper band
    """
    # Validate
    length = int(v_lowerbound(length, 1, 21, strict=False))
    std = float(v_pos_default(std, 2.0))
    arrays = v_arrays(3 * length - 1, close)
    if arrays is None:
        return
    c, = arrays

    # Calculate
    rate = 100 * (divide(c, sma(c, length)) - 1)
    middle = sma(rate, 2 * length)
    distance = std * deviation(rate, 2 * length)

    # Offset, Fill, Name and Category
    _props = f"_{length}_{std}"
    data = {
        f"MADR{_props}": rate,
        f"MADRl{_props}": middle - distance,
        f"MADRm{_props}": middle,
        f"MADRu{_props}": middle + distance
    }
    return finish(
        data, f"MADR{_props}", "volatility", close.index, offset, kwargs
    )


def offset_hv(
    close: Series, fast: Int = None, slow: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Offset Historical Volatility

    The volatility of the last bars, divided by the one of the bars before
    them. Above 1 the volatility grows, below 1 it shrinks.

    Sources:
        * David Varadi, "3/10 Offset HV as a Mean-Reversion Filter",
          CSS Analytics, 2010

    Parameters:
        close (pd.Series): ```close``` Series
        fast (int): Number of the last returns, at least 2. Default: ```3```
        slow (int): Number of the returns before them, at least 2.
            Default: ```10```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    fast = int(v_lowerbound(fast, 2, 3, strict=False))
    slow = int(v_lowerbound(slow, 2, 10, strict=False))
    arrays = v_arrays(fast + slow + 1, close)
    if arrays is None:
        return
    c, = arrays

    # Calculate
    log_close = _log(c)
    change = log_close - shift(log_close)
    result = divide(
        deviation(change, fast, ddof=1),
        shift(deviation(change, slow, ddof=1), fast)
    )

    # Offset, Fill, Name and Category
    return finish(
        result, f"OHV_{fast}_{slow}", "volatility", close.index, offset,
        kwargs
    )


def pbands(
    close: Series, length: Int = None, std: IntFloat = None,
    smooth: Int = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Smoothed Bollinger Bands

    Bollinger Bands whose three lines are averaged again. The calmer lines
    give less signals by a single bar.

    Sources:
        * After the bands of John Bollinger

    See Also:
        ```bbands```

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        std (float): Standard deviations to the bands. Default: ```2.0```
        smooth (int): Period of the second average. Default: ```2```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns: lower band, middle, upper band
    """
    # Validate
    length = int(v_lowerbound(length, 1, 20, strict=False))
    std = float(v_pos_default(std, 2.0))
    smooth = int(v_lowerbound(smooth, 1, 2, strict=False))
    arrays = v_arrays(length + smooth - 1, close)
    if arrays is None:
        return
    c, = arrays

    # Calculate
    middle = sma(c, length)
    distance = std * deviation(c, length)

    # Offset, Fill, Name and Category
    _props = f"_{length}_{std}_{smooth}"
    data = {
        f"PBANDl{_props}": sma(middle - distance, smooth),
        f"PBANDm{_props}": sma(middle, smooth),
        f"PBANDu{_props}": sma(middle + distance, smooth)
    }
    return finish(
        data, f"PBAND{_props}", "volatility", close.index, offset, kwargs
    )
