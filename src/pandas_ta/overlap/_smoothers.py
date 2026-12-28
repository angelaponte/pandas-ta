# -*- coding: utf-8 -*-
"""Moving averages and filters that adapt, lead or fit the price."""
from numba import njit
from numpy import (
    abs as npabs, arange, exp, floor, full, isnan, linspace, log,
    nan, vander, where, zeros_like
)
from numpy.linalg import qr, solve
from pandas import DataFrame, Series

from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.ma import ma
from pandas_ta.utils import (
    v_choice, v_lowerbound, v_mamode, v_pos_default, v_scalar
)
from pandas_ta.utils._arrays import (
    ema, highest, lowest, shift, sma, v_arrays
)
from pandas_ta.utils._pivots import on_valid
from pandas_ta.utils._result import finish
from pandas_ta.utils._windows import rolling_dot

__all__ = [
    "dickson", "ehlers_filter", "gframa", "gmma", "laguerre", "pma",
    "polyreg", "trama", "vama", "zlec"
]


def vama(
    close: Series, volume: Series, length: Int = None,
    volume_length: Int = None, factor: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Volume Adjusted Moving Average

    An average over units of volume instead of bars. Bars with a high volume
    count more, and the average becomes faster when the volume is high.

    Sources:
        * Richard W. Arms, "Trading Without Fear", 1996

    Parameters:
        close (pd.Series): ```close``` Series
        volume (pd.Series): ```volume``` Series
        length (int): Units of volume in the average. Default: ```20```
        volume_length (int): Bars of the mean volume. Default: ```50```
        factor (float): Part of the mean volume that is one unit.
            Default: ```0.67```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = int(v_lowerbound(length, 1, 20, strict=False))
    volume_length = int(v_lowerbound(volume_length, 1, 50, strict=False))
    factor = float(v_pos_default(factor, 0.67))
    arrays = v_arrays(volume_length, close, volume)

    if arrays is None:
        return

    # Calculate
    result = on_valid(nb_vama, *arrays, args=(length, volume_length, factor))

    # Offset, Fill, Name and Category
    return finish(
        result, f"VAMA_{length}_{volume_length}", "overlap",
        close.index, offset, kwargs
    )


@njit(cache=True)
def nb_vama(price, volume, length, volume_length, factor):
    result = full(price.size, nan)
    for t in range(volume_length - 1, price.size):
        total = 0.0
        for j in range(t - volume_length + 1, t + 1):
            total += volume[j]
        # Counted in volume instead of units: the same after the division
        needed = length * factor * total / volume_length
        if not needed > 0.0:
            continue

        missing, weighted = needed, 0.0
        for j in range(t, -1, -1):
            if volume[j] >= missing:
                result[t] = (weighted + missing * price[j]) / needed
                break
            missing -= volume[j]
            weighted += volume[j] * price[j]
    return result


def trama(
    high: Series, low: Series, close: Series, length: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Trend Regularity Adaptive Moving Average

    An average whose speed is the square of how often a new extreme occurs.
    It follows the price in a trend and is almost flat in a range.

    Sources:
        * LuxAlgo, Trend Regularity Adaptive Moving Average

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```99```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = int(v_lowerbound(length, 1, 99, strict=False))
    arrays = v_arrays(2 * length, high, low, close)

    if arrays is None:
        return

    # Calculate
    np_high, np_low, np_close = arrays
    top, bottom = highest(np_high, length), lowest(np_low, length)
    last_top, last_bottom = shift(top), shift(bottom)

    extreme = where((top > last_top) | (bottom < last_bottom), 1.0, 0.0)
    extreme[isnan(top + last_top + bottom + last_bottom)] = nan
    result = on_valid(nb_adaptive, np_close, sma(extreme, length) ** 2)

    # Offset, Fill, Name and Category
    return finish(
        result, f"TRAMA_{length}", "overlap", high.index, offset, kwargs
    )


@njit(cache=True)
def nb_adaptive(price, speed):
    result = full(price.size, nan)
    if price.size == 0:
        return result
    result[0] = price[0]
    for t in range(1, price.size):
        last = result[t - 1]
        result[t] = last + speed[t] * (price[t] - last)
    return result


def zlec(
    close: Series, length: Int = None, gain_limit: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Zero Lag Indicator (Error Correcting)

    An EMA that corrects its own error with the gain that brings it closest
    to the price. It is above its EMA in a rising market and below it in a
    falling one.

    Sources:
        * John Ehlers and Ric Way, "Zero Lag (Well, Almost)", 2010

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        gain_limit (float): The largest gain. Default: ```5.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: the error corrected average, the EMA
    """
    # Validate
    length = int(v_lowerbound(length, 1, 20, strict=False))
    gain_limit = float(v_pos_default(gain_limit, 5.0))
    arrays = v_arrays(length, close)

    if arrays is None:
        return

    # Calculate
    average = ema(arrays[0], length)
    corrected = on_valid(
        nb_zlec, arrays[0], average, args=(length, gain_limit)
    )

    # Offset, Fill, Name and Category
    _props = f"_{length}_{gain_limit}"
    data = {f"ZLEC{_props}": corrected, f"ZLECe{_props}": average}
    return finish(
        data, f"ZLEC{_props}", "overlap", close.index, offset, kwargs
    )


@njit(cache=True)
def nb_zlec(price, average, length, gain_limit):
    result = full(price.size, nan)
    if price.size == 0:
        return result

    alpha = 2.0 / (length + 1.0)
    # The small number is for limits like 0.3, which are not exact
    last_step = floor(20.0 * gain_limit + 1e-9)
    result[0] = average[0]
    for t in range(1, price.size):
        last = result[t - 1]
        base = alpha * average[t] + (1.0 - alpha) * last
        slope = alpha * (price[t] - last)
        if slope == 0.0:
            result[t] = base
            continue

        # The error is 0 at this step; the best whole step is next to it
        exact = 10.0 * ((price[t] - base) / slope + gain_limit)
        first = floor(min(max(exact, 0.0), last_step))
        best = nan
        for step in (first, min(first + 1.0, last_step)):
            value = base + slope * (step / 10.0 - gain_limit)
            if isnan(best) or abs(price[t] - value) < abs(price[t] - best):
                best = value
        result[t] = best
    return result


def dickson(
    close: Series, length: Int = None, hma_length: Int = None,
    gain_limit: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Dickson Moving Average

    The mean of an error correcting average and a short Hull average. It is
    smooth and has little lag.

    Sources:
        * Nathan Dickson

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Period of the error correcting average.
            Default: ```30```
        hma_length (int): Period of the Hull average, at least 2.
            Default: ```7```
        gain_limit (float): The largest gain. Default: ```5.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = int(v_lowerbound(length, 1, 30, strict=False))
    hma_length = int(v_lowerbound(hma_length, 2, 7, strict=False))
    gain_limit = float(v_pos_default(gain_limit, 5.0))
    arrays = v_arrays(length + hma_length, close)

    if arrays is None:
        return

    # Calculate
    price = arrays[0]
    hull = ma(
        "hma", Series(price, index=close.index), length=hma_length,
        talib=False
    )
    if hull is None:
        return

    corrected = on_valid(
        nb_zlec, price, ema(price, length), args=(length, gain_limit)
    )
    result = 0.5 * (corrected + hull.to_numpy())

    # Offset, Fill, Name and Category
    return finish(
        result, f"DICKSON_{length}_{hma_length}", "overlap",
        close.index, offset, kwargs
    )


def laguerre(
    close: Series, gamma: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Laguerre Filter

    A smooth average with only four values of memory. A higher gamma makes
    it smoother and slower.

    Sources:
        * John Ehlers, "Time Warp - Without Space Travel", 2004

    See Also:
        ```alf```, ```lrsi```

    Parameters:
        close (pd.Series): ```close``` Series
        gamma (float): The damping, between 0 and 1. Default: ```0.8```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    gamma = v_scalar(gamma, 0.8)
    gamma = float(gamma) if 0 < gamma < 1 else 0.8
    arrays = v_arrays(4, close)

    if arrays is None:
        return

    # Calculate
    result = on_valid(nb_laguerre, arrays[0], args=(gamma,))

    # Offset, Fill, Name and Category
    return finish(
        result, f"LAGUERRE_{gamma}", "overlap", close.index, offset, kwargs
    )


@njit(cache=True)
def nb_laguerre(price, gamma):
    result = full(price.size, nan)
    if price.size == 0:
        return result

    a = b = c = d = price[0]
    result[0] = price[0]
    for t in range(1, price.size):
        last_a, last_b, last_c = a, b, c
        a = (1.0 - gamma) * price[t] + gamma * last_a
        b = -gamma * a + last_a + gamma * last_b
        c = -gamma * b + last_b + gamma * last_c
        d = -gamma * c + last_c + gamma * d
        result[t] = (a + 2.0 * b + 2.0 * c + d) / 6.0
    return result


def gmma(
    close: Series, mamode: str = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Guppy Multiple Moving Averages

    Six short averages show what traders do and six long ones what investors
    do. A trend is strong if the two groups are apart, and may change when
    they come together and cross.

    Sources:
        * Daryl Guppy, "Trend Trading", 2004

    See Also:
        ```mmar```, ```rainbow```

    Parameters:
        close (pd.Series): ```close``` Series
        mamode (str): See ```help(ta.ma)```. Default: ```"ema"```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 12 columns: averages of 3, 5, 8, 10, 12, 15
            (traders) and 30, 35, 40, 45, 50, 60 (investors) bars
    """
    # Validate
    mamode = v_mamode(mamode, "ema")
    arrays = v_arrays(60, close)

    if arrays is None:
        return

    # Calculate
    price = Series(arrays[0], index=close.index)
    data = {}
    for n in (3, 5, 8, 10, 12, 15, 30, 35, 40, 45, 50, 60):
        average = ma(mamode, price, length=n, talib=False)
        if average is None:
            return
        # Some averages repeat the last result on a missing bar
        data[f"GMMA_{n}"] = average.where(price.notna())

    # Offset, Fill, Name and Category
    return finish(data, "GMMA", "overlap", close.index, offset, kwargs)


def ehlers_filter(
    close: Series, length: Int = None, mode: str = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Ehlers Filter

    A weighted average in which the bars where the price moves most have the
    largest weights. It follows sharp moves fast and ignores small ones.

    Sources:
        * John Ehlers, "Ehlers Filters", 2001
        * John Ehlers, "Rocket Science for Traders", 2001

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```15```
        mode (str): The weights: "distance" to the prices before, or
            "momentum" of the smoothed price. Default: ```"distance"```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = int(v_lowerbound(length, 1, 15, strict=False))
    mode = v_choice(mode, "distance", ("distance", "momentum"))
    momentum = mode == "momentum"
    arrays = v_arrays(length + 8 if momentum else 2 * length - 1, close)

    if arrays is None:
        return

    # Calculate
    price = arrays[0]
    if momentum:
        smooth = (
            price + 2 * shift(price) + 2 * shift(price, 2) + shift(price, 3)
        ) / 6
        weights = npabs(smooth - shift(smooth, 5))
    else:
        weights = zeros_like(price)
        for k in range(1, length):
            weights += (price - shift(price, k)) ** 2
    result = nb_weighted_mean(price, weights, length)

    # Offset, Fill, Name and Category
    _name = "EFILTERm" if momentum else "EFILTER"
    return finish(
        result, f"{_name}_{length}", "overlap", close.index, offset, kwargs
    )


@njit(cache=True)
def nb_weighted_mean(price, weights, length):
    result = full(price.size, nan)
    for t in range(length - 1, price.size):
        total = weighted = 0.0
        for j in range(t - length + 1, t + 1):
            total += weights[j]
            weighted += weights[j] * price[j]
        # Missing values make the sums missing, and so the result
        result[t] = price[t] if total == 0.0 else weighted / total
    return result


def gframa(
    high: Series, low: Series, length: Int = None, fast: Int = None,
    slow: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Generalized Fractal Adaptive Moving Average

    An average whose speed depends on the fractal dimension of the prices,
    between two limits. It is fast in a trend and slow in a range.

    Sources:
        * John Ehlers, "FRAMA", 2005

    See Also:
        ```frama```

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        length (int): The period, an even number of at least 4.
            Default: ```16```
        fast (int): Period of the fastest average. Default: ```1```
        slow (int): Period of the slowest average. Default: ```198```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = int(v_lowerbound(length, 4, 16, strict=False))
    length += length % 2
    fast = int(v_lowerbound(fast, 1, 1, strict=False))
    slow = int(v_lowerbound(slow, 1, 198, strict=False))
    if not fast < slow:
        fast, slow = 1, 198
    arrays = v_arrays(length, high, low)

    if arrays is None:
        return

    # Calculate
    result = on_valid(nb_gframa, *arrays, args=(length, fast, slow))

    # Offset, Fill, Name and Category
    return finish(
        result, f"GFRAMA_{length}_{fast}_{slow}", "overlap",
        high.index, offset, kwargs
    )


@njit(cache=True)
def nb_gframa(high, low, length, fast, slow):
    result = full(high.size, nan)
    half = length // 2
    slowest = 2.0 / (slow + 1.0)
    dimension = 1.0
    for t in range(length - 1, high.size):
        middle = t - half + 1
        old_high = high[t - length + 1:middle].max()
        old_low = low[t - length + 1:middle].min()
        new_high = high[middle:t + 1].max()
        new_low = low[middle:t + 1].min()

        n1 = (new_high - new_low) / half
        n2 = (old_high - old_low) / half
        n3 = (max(old_high, new_high) - min(old_low, new_low)) / length
        if n1 > 0.0 and n2 > 0.0 and n3 > 0.0:
            dimension = log((n1 + n2) / n3) / log(2.0)

        price = 0.5 * (high[t] + low[t])
        if t == length - 1:
            result[t] = price
            continue

        alpha = exp(log(slowest) * (dimension - 1.0))
        alpha = min(max(alpha, 0.01), 1.0)
        period = (2.0 - alpha) / alpha
        period = (slow - fast) * (period - 1.0) / (slow - 1.0) + fast
        alpha = min(max(2.0 / (period + 1.0), slowest), 1.0)
        result[t] = result[t - 1] + alpha * (price - result[t - 1])
    return result


def pma(
    close: Series, length: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Predictive Moving Average

    A weighted average minus its own lag, with a trigger. The trend turns
    where the two lines cross.

    Sources:
        * John Ehlers, "Rocket Science for Traders", 2001, chapter 20

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```7```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: the average, the trigger
    """
    # Validate
    length = int(v_lowerbound(length, 1, 7, strict=False))
    arrays = v_arrays(2 * length + 2, close)

    if arrays is None:
        return

    # Calculate
    first = _weighted(arrays[0], length)
    average = 2 * first - _weighted(first, length)
    trigger = _weighted(average, 4)

    # Offset, Fill, Name and Category
    data = {f"PMA_{length}": average, f"PMAs_{length}": trigger}
    return finish(
        data, f"PMA_{length}", "overlap", close.index, offset, kwargs
    )


def _weighted(x, n):
    weights = arange(1.0, n + 1.0)
    return rolling_dot(x, weights / weights.sum())


def polyreg(
    close: Series, length: Int = None, degree: Int = None,
    horizon: Int = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Polynomial Regression

    The curve that fits the last prices best, its distance to the price and
    where it goes. A large distance shows a price that ran away from it.

    Sources:
        * C. F. Gauss, method of least squares

    See Also:
        ```linreg```

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period, at least 3. Default: ```50```
        degree (int): Degree of the polynomial, 1 to 5 and smaller than
            ```length - 1```. Default: ```2```
        horizon (int): Bars from the last bar to the forecast.
            Default: ```1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns: the curve on the last bar, the price
            minus the curve, the forecast of the curve
    """
    # Validate
    length = int(v_lowerbound(length, 3, 50, strict=False))
    degree = int(v_lowerbound(degree, 1, 2, strict=False))
    if degree > 5 or degree >= length - 1:
        degree = 2 if length > 3 else 1
    horizon = int(v_lowerbound(horizon, 1, 1, strict=False))
    arrays = v_arrays(length, close)

    if arrays is None:
        return

    # Calculate
    price = arrays[0]
    curve = rolling_dot(price, _fit_weights(length, degree, 0))
    forecast = rolling_dot(price, _fit_weights(length, degree, horizon))

    # Offset, Fill, Name and Category
    _props = f"_{length}_{degree}"
    data = {
        f"POLY{_props}": curve,
        f"POLYr{_props}": price - curve,
        f"POLYf{_props}": forecast
    }
    return finish(
        data, f"POLY{_props}", "overlap", close.index, offset, kwargs
    )


def _fit_weights(length, degree, ahead):
    # Positions of -1 .. 1 keep the powers independent of each other
    q, r = qr(vander(linspace(-1, 1, length), degree + 1))
    target = vander([1 + 2 * ahead / (length - 1)], degree + 1)[0]
    return q @ solve(r.T, target)
