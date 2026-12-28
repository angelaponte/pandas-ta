# -*- coding: utf-8 -*-
# Adapted from Wickra (MIT License), rewritten in Python with changes. See
# THIRD_PARTY_LICENSES.
"""Bands and channels from the R community"""
from numba import njit
from numpy import empty, full, isnan, nan, where
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import v_lowerbound, v_pos_default
from pandas_ta.utils._arrays import (
    deviation,
    highest,
    linear,
    lowest,
    nb_rolling_medad,
    quantile,
    residual,
    sma,
    v_arrays,
    wilder_atr
)
from pandas_ta.utils._result import finish
from pandas_ta.utils._windows import nb_distance, nb_slide

__all__ = [
    "atr_bands",
    "bomar",
    "double_bb",
    "hurst_channel",
    "linreg_channel",
    "median_channel",
    "projection_bands",
    "quartile_bands",
    "stderr_bands",
]


def atr_bands(
    high: Series, low: Series, close: Series, length: Int = None,
    multiplier: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """ATR Bands

    Bands around the ```close``` with a distance of some Average True Ranges.

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```14```
        multiplier (float): The number of ranges. Default: ```2.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns: lower, middle and upper
    """
    # Validate
    length = v_pos_default(length, 14)
    multiplier = v_pos_default(multiplier, 2.0)
    data = v_arrays(length, high, low, close)
    if data is None:
        return

    # Calculate
    h, l, c = data
    distance = multiplier * wilder_atr(h, l, c, length)
    middle = where(isnan(distance), nan, c)
    _props = f"_{length}_{multiplier}"

    # Offset, Fill, Name and Category
    data = {
        f"ATRBl{_props}": c - distance,
        f"ATRBm{_props}": middle,
        f"ATRBu{_props}": c + distance
    }
    return finish(data, f"ATRB{_props}", "volatility", high.index, offset, kwargs)


def bomar(
    close: Series, length: Int = None, coverage: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Bomar Bands

    John Bollinger's name for Marc Chaikin and Bob Brogan's bands: they have
    the distance that includes 85% of the last closes.

    Sources:
        * John Bollinger, "Bollinger on Bollinger Bands", 2001

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        coverage (float): Part of the closes between the bands, at most 1.
            Default: ```0.85```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns: lower, middle and upper
    """
    # Validate
    length = v_lowerbound(length, 1, 20)
    coverage = v_pos_default(coverage, 0.85)
    data = v_arrays(length, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    middle = sma(c, length)
    distance = nb_coverage(c, middle, length, min(coverage, 1.0))
    _props = f"_{length}_{coverage}"

    # Offset, Fill, Name and Category
    data = {
        f"BOMARl{_props}": middle - distance,
        f"BOMARm{_props}": middle,
        f"BOMARu{_props}": middle + distance
    }
    return finish(data, f"BOMAR{_props}", "volatility", close.index, offset, kwargs)


@njit(cache=True)
def nb_coverage(x, middle, n, q):
    result = full(x.size, nan)
    ordered, size = empty(n), 0
    for i in range(x.size):
        size = nb_slide(ordered, size, x[i - n] if i >= n else nan, x[i])
        if size == n and not isnan(middle[i]):
            result[i] = nb_distance(ordered, middle[i], q)
    return result


def double_bb(
    close: Series, length: Int = None, inner: IntFloat = None,
    outer: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Double Bollinger Bands

    Kathy Lien's two Bollinger Bands. Between the two upper bands is the zone
    for buying, between the two lower ones the zone for selling.

    Sources:
        * Kathy Lien, "The Little Book of Currency Trading", 2010

    See Also:
        ```bbands```

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        inner (float): Standard deviations of the inner bands. Default:
            ```1.0```
        outer (float): Standard deviations of the outer bands. Default:
            ```2.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 5 columns: outer lower, inner lower, middle, inner
            upper and outer upper
    """
    # Validate
    length = v_lowerbound(length, 1, 20)
    inner = v_pos_default(inner, 1.0)
    outer = v_pos_default(outer, 2.0)
    data = v_arrays(length, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    middle, std = sma(c, length), deviation(c, length)
    _props = f"_{length}_{inner}_{outer}"

    # Offset, Fill, Name and Category
    data = {
        f"DBBlo{_props}": middle - outer * std,
        f"DBBli{_props}": middle - inner * std,
        f"DBBm{_props}": middle,
        f"DBBui{_props}": middle + inner * std,
        f"DBBuo{_props}": middle + outer * std
    }
    return finish(data, f"DBB{_props}", "volatility", close.index, offset, kwargs)


def hurst_channel(
    high: Series, low: Series, close: Series, length: Int = None,
    multiplier: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Hurst Channel

    Bands around the average with a distance that is a part of the range of the
    period, after the channels of J. M. Hurst.

    Sources:
        * J. M. Hurst, "The Profit Magic of Stock Transaction Timing", 1970

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        multiplier (float): Part of the range. Default: ```0.5```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns: lower, middle and upper
    """
    # Validate
    length = v_pos_default(length, 20)
    multiplier = v_pos_default(multiplier, 0.5)
    data = v_arrays(length, high, low, close)
    if data is None:
        return

    # Calculate
    h, l, c = data
    middle = sma(c, length)
    distance = multiplier * (highest(h, length) - lowest(l, length))
    _props = f"_{length}_{multiplier}"

    # Offset, Fill, Name and Category
    data = {
        f"HURSTCl{_props}": middle - distance,
        f"HURSTCm{_props}": middle,
        f"HURSTCu{_props}": middle + distance
    }
    return finish(data, f"HURSTC{_props}", "volatility", high.index, offset, kwargs)


def linreg_channel(
    close: Series, length: Int = None, std: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Linear Regression Channel

    The end of the line of least squares of each period, with bands at a
    distance of some standard deviations of the prices from the line.

    Sources:
        * Gilbert Raff, "Trading the Regression Channel", 1991

    See Also:
        ```sdc``` and ```stderr_bands```

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        std (float): The number of deviations. Default: ```2.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns: lower, middle and upper
    """
    # Validate
    length = v_lowerbound(length, 1, 20)
    std = v_pos_default(std, 2.0)
    data = v_arrays(length, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    _, middle = linear(c, length)
    distance = std * residual(c, length)
    _props = f"_{length}_{std}"

    # Offset, Fill, Name and Category
    data = {
        f"LRCl{_props}": middle - distance,
        f"LRCm{_props}": middle,
        f"LRCu{_props}": middle + distance
    }
    return finish(data, f"LRC{_props}", "volatility", close.index, offset, kwargs)


def stderr_bands(
    close: Series, length: Int = None, multiplier: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Standard Error Bands

    Jon Andersen's bands around the line of least squares of each period, with
    a distance of some standard errors: they are near each other while the
    price has a trend.

    Sources:
        * Jon Andersen, "Standard Error Bands", Technical Analysis of
          Stocks & Commodities, September 1996

    See Also:
        ```linreg_channel```

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```21```
        multiplier (float): The number of standard errors. Default: ```2.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns: lower, middle and upper
    """
    # Validate
    length = v_lowerbound(length, 2, 21)
    multiplier = v_pos_default(multiplier, 2.0)
    data = v_arrays(length, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    _, middle = linear(c, length)
    distance = multiplier * residual(c, length, 2)
    _props = f"_{length}_{multiplier}"

    # Offset, Fill, Name and Category
    data = {
        f"SEBl{_props}": middle - distance,
        f"SEBm{_props}": middle,
        f"SEBu{_props}": middle + distance
    }
    return finish(data, f"SEB{_props}", "volatility", close.index, offset, kwargs)


def median_channel(
    close: Series, length: Int = None, std: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Median Channel

    The median of the period with bands at a distance of some median absolute
    deviations. Extreme prices have less effect than on Bollinger Bands.

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        std (float): The number of deviations. Default: ```2.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns: lower, middle and upper
    """
    # Validate
    length = v_lowerbound(length, 1, 20)
    std = v_pos_default(std, 2.0)
    data = v_arrays(length, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    middle, distance = nb_rolling_medad(c, length)
    distance *= std
    _props = f"_{length}_{std}"

    # Offset, Fill, Name and Category
    data = {
        f"MEDCl{_props}": middle - distance,
        f"MEDCm{_props}": middle,
        f"MEDCu{_props}": middle + distance
    }
    return finish(data, f"MEDC{_props}", "volatility", close.index, offset, kwargs)


def quartile_bands(
    close: Series, length: Int = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Quartile Bands

    The quartiles of the closes of the period: half of them are between the
    bands.

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns: lower quartile, median and upper quartile
    """
    # Validate
    length = v_lowerbound(length, 1, 20)
    data = v_arrays(length, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    lower, middle, upper = [quantile(c, length, x) for x in (0.25, 0.5, 0.75)]

    # Offset, Fill, Name and Category
    data = {
        f"QBl_{length}": lower,
        f"QBm_{length}": middle,
        f"QBu_{length}": upper
    }
    return finish(data, f"QB_{length}", "volatility", close.index, offset, kwargs)


def projection_bands(
    high: Series, low: Series, length: Int = None, offset: Int = None,
    **kwargs: DictLike
) -> DataFrame:
    """Projection Bands

    Mel Widner's bands: all the highs and lows of the period are moved to the
    current bar along the slope of their lines of least squares, and the bands
    are the highest and lowest one. So the price is never outside of them.

    Sources:
        * Mel Widner, "Signaling Change with Projection Bands", Technical
          Analysis of Stocks & Commodities, July 1995

    See Also:
        ```po```

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        length (int): The period. Default: ```14```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns: lower, middle and upper
    """
    # Validate
    length = v_lowerbound(length, 1, 14)
    data = v_arrays(length, high, low)
    if data is None:
        return

    # Calculate
    h, l = data
    upper = nb_projection(h, linear(h, length)[0], length)
    lower = -nb_projection(-l, -linear(l, length)[0], length)

    # Offset, Fill, Name and Category
    data = {
        f"PROJBl_{length}": lower,
        f"PROJBm_{length}": (lower + upper) / 2,
        f"PROJBu_{length}": upper
    }
    return finish(data, f"PROJB_{length}", "volatility", high.index, offset, kwargs)


@njit(cache=True)
def nb_projection(x, slope, n):
    """The largest of ```n``` values after each follows the slope"""
    result = full(x.size, nan)
    for i in range(n - 1, x.size):
        if isnan(slope[i]):
            continue
        largest = x[i]
        for j in range(1, n):
            largest = max(largest, x[i - j] + slope[i] * j)
        result[i] = largest
    return result
