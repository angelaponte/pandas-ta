# -*- coding: utf-8 -*-
# Adapted from Wickra (MIT License), rewritten in Python with changes. See
# THIRD_PARTY_LICENSES.
"""Rolling statistics of one Series from the R community"""
from numba import njit
from numpy import (
    clip,
    floor,
    full,
    isnan,
    log,
    log2,
    minimum,
    nan,
    sort,
    sqrt,
    uint8,
    zeros
)
from pandas import Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import v_lowerbound, v_pos_default
from pandas_ta.utils._arrays import (
    deviation,
    divide,
    highest,
    lowest,
    nb_rolling_medad,
    quantile,
    residual,
    sma,
    v_arrays
)
from pandas_ta.utils._result import finish

__all__ = [
    "autocorr",
    "cv",
    "detrended_stdev",
    "iqr",
    "jarque_bera",
    "medad",
    "minmax_scaler",
    "rsquared",
    "sampen",
    "shannon",
]


def autocorr(
    close: Series, length: Int = None, lag: Int = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Autocorrelation

    The correlation of the prices of the period with the ones some bars before,
    from ```-1``` to ```1```. Use it with returns to find out if they tend to
    continue (above zero) or to reverse (below zero).

    Sources:
        * [wikipedia](https://en.wikipedia.org/wiki/Autocorrelation)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        lag (int): Number of bars between the two values, less than length.
            Default: ```1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is empty if all the prices are the same
    """
    # Validate
    length = v_pos_default(length, 20)
    lag = v_pos_default(lag, 1)
    data = v_arrays(length, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    result = nb_autocorr(c, length, lag)

    # Offset, Fill, Name and Category
    return finish(
        result, f"ACF_{length}_{lag}", "statistics", close.index, offset,
        kwargs
    )


@njit(cache=True)
def nb_autocorr(x, n, lag):
    result = full(x.size, nan)
    for i in range(n - 1, x.size):
        d = x[i - n + 1:i + 1]
        if not d.min() < d.max():
            continue  # Without a deviation it is not defined
        d = d - d.mean()
        squares = (d * d).sum()
        if squares > 0:
            result[i] = (d[:max(n - lag, 0)] * d[lag:]).sum() / squares
    return result


def cv(
    close: Series, length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Coefficient of Variation

    The standard deviation of the period divided by its average, so that assets
    with different prices can be compared.

    Sources:
        * [wikipedia](https://en.wikipedia.org/wiki/Coefficient_of_variation)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_lowerbound(length, 1, 20)
    data = v_arrays(length, close)
    if data is None:
        return

    # Calculate
    c = data[0]

    # Offset, Fill, Name and Category
    return finish(
        divide(deviation(c, length), sma(c, length)), f"CV_{length}",
        "statistics", close.index, offset, kwargs
    )


def iqr(
    close: Series, length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Interquartile Range

    The difference between the upper and the lower quartile of the period.
    Unlike the standard deviation, a few extreme prices do not change it.

    Sources:
        * [wikipedia](https://en.wikipedia.org/wiki/Interquartile_range)

    See Also:
        ```quartile_bands```

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_lowerbound(length, 1, 20)
    data = v_arrays(length, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    result = quantile(c, length, 0.75) - quantile(c, length, 0.25)

    # Offset, Fill, Name and Category
    return finish(
        result, f"IQR_{length}", "statistics", close.index, offset, kwargs
    )


def jarque_bera(
    close: Series, length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Jarque-Bera Test

    How far the values of the period are from a normal distribution, from their
    skewness and kurtosis. It is about ```2``` for normally distributed values,
    and a value of more than ```6``` is significant at 5% if the period is
    long. Use it with returns.

    Sources:
        * Carlos M. Jarque and Anil K. Bera, "Efficient tests for
          normality, homoscedasticity and serial independence of regression
          residuals", 1980

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```60```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is empty if all the prices are the same
    """
    # Validate
    length = v_lowerbound(length, 1, 60)
    data = v_arrays(length, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    result = nb_jarque_bera(c, length)

    # Offset, Fill, Name and Category
    return finish(result, f"JB_{length}", "statistics", close.index, offset, kwargs)


@njit(cache=True)
def nb_jarque_bera(x, n):
    result = full(x.size, nan)
    for i in range(n - 1, x.size):
        d = x[i - n + 1:i + 1]
        if not d.min() < d.max():
            continue  # Without a deviation it is not defined
        d = d - d.mean()
        m2 = (d ** 2).mean()
        if m2 > 0:
            d = d / sqrt(m2)
            skew, kurtosis = (d ** 3).mean(), (d ** 4).mean() - 3
            result[i] = n / 6 * (skew ** 2 + kurtosis ** 2 / 4)
    return result


def medad(
    close: Series, length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Median Absolute Deviation

    The median of the distances from the median of the period. Unlike the
    standard deviation, a few extreme prices do not change it.

    Sources:
        * [wikipedia](https://en.wikipedia.org/wiki/Median_absolute_deviation)

    See Also:
        ```mad``` for the mean absolute deviation

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 20)
    data = v_arrays(length, close)
    if data is None:
        return

    # Calculate
    c = data[0]

    # Offset, Fill, Name and Category
    return finish(
        nb_rolling_medad(c, length)[1], f"MEDAD_{length}", "statistics",
        close.index, offset, kwargs
    )


def minmax_scaler(
    close: Series, length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Rolling Min-Max Scaler

    The position of the price between the lowest and highest one of the period,
    from ```0``` to ```1```.

    Sources:
        * [wikipedia](https://en.wikipedia.org/wiki/Feature_scaling)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is 0.5 if all the prices are the same
    """
    # Validate
    length = v_lowerbound(length, 1, 20)
    data = v_arrays(length, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    low = lowest(c, length)

    # Offset, Fill, Name and Category
    return finish(
        divide(c - low, highest(c, length) - low, 0.5), f"MINMAX_{length}",
        "statistics", close.index, offset, kwargs
    )


def rsquared(
    close: Series, length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """R-Squared

    How much of the variance of the period follows from its linear regression,
    from ```0``` (no trend) to ```1``` (a straight line).

    Sources:
        * Tushar S. Chande and Stanley Kroll, "The New Technical Trader",
          1994

    See Also:
        ```linreg``` with ```r=True``` for the correlation

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```14```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is empty if all the prices are the same
    """
    # Validate
    length = v_lowerbound(length, 1, 14)
    data = v_arrays(length, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    variance = deviation(c, length) ** 2
    result = 1 - divide(residual(c, length) ** 2, variance)

    # Offset, Fill, Name and Category
    return finish(
        clip(result, 0, 1), f"RSQ_{length}", "statistics", close.index, offset,
        kwargs
    )


def sampen(
    close: Series, length: Int = None, size: Int = None,
    tolerance: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Sample Entropy

    How unpredictable the prices of the period are: it is small if short
    sequences that are alike are also followed by similar prices. It is the
    negative logarithm of the share of the pairs that still match with one more
    price.

    Sources:
        * Joshua S. Richman and J. Randall Moorman, "Physiological
          time-series analysis using approximate entropy and sample
          entropy", 2000

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```30```
        size (int): Number of prices of a sequence, less than length - 1.
            Default: ```2```
        tolerance (float): Prices match if their difference is not larger than
            this number of standard deviations. Default: ```0.2```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is empty if no sequences match, or if all prices
            of the period are equal. If none still matches with one more price,
            it is calculated as if there was one
    """
    # Validate
    length = v_lowerbound(length, 4, 30)
    size = v_pos_default(size, 2)
    tolerance = v_pos_default(tolerance, 0.2)
    data = v_arrays(length, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    size = size if size < length - 1 else 2
    result = nb_sampen(c, length, size, tolerance)

    # Offset, Fill, Name and Category
    return finish(
        result, f"SAMPEN_{length}_{size}_{tolerance}", "statistics",
        close.index, offset, kwargs
    )


@njit(cache=True)
def nb_sampen(x, n, size, tolerance):
    result = full(x.size, nan)
    near, match = zeros(n, dtype=uint8), zeros(n, dtype=uint8)
    for end in range(n, x.size + 1):
        window = x[end - n:end]
        limit = tolerance * window.std()
        # The deviation of equal prices can also be a rounding error
        if not limit > 0 or window.min() == window.max():
            continue
        matches = longer = 0
        for lag in range(1, n - size):  # All pairs with the same distance
            for i in range(n - lag):
                near[i] = abs(window[i + lag] - window[i]) <= limit
            pairs = n - size - lag
            count = 0
            for i in range(pairs):
                match[i] = near[i]
                count += match[i]
            for k in range(1, size + 1):
                if count == 0:
                    break
                if k == size:
                    matches += count
                count = 0
                for i in range(pairs):
                    match[i] &= near[i + k]
                    count += match[i]
            longer += count
        if matches > 0:
            result[end - 1] = log(matches / max(longer, 1))
    return result


def shannon(
    close: Series, length: Int = None, bins: Int = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Shannon Entropy

    How evenly the prices of the period are spread over their range, in bits:
    ```0``` if they are all in the same part of the range, and the logarithm of
    ```bins``` if all parts have as many.

    Sources:
        * Claude E. Shannon, "A Mathematical Theory of Communication", 1948

    See Also:
        ```entropy``` for the entropy of the shares of the prices

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        bins (int): Number of equal parts of the range. Default: ```8```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_lowerbound(length, 1, 20)
    bins = v_lowerbound(bins, 1, 8)
    data = v_arrays(length, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    result = nb_shannon(c, length, bins)

    # Offset, Fill, Name and Category
    return finish(
        result, f"SHANNON_{length}_{bins}", "statistics", close.index, offset,
        kwargs
    )


@njit(cache=True)
def nb_shannon(x, n, bins):
    result = full(x.size, nan)
    for i in range(n - 1, x.size):
        window = x[i - n + 1:i + 1]
        if isnan(window).any():
            continue
        low = window.min()
        width = (window.max() - low) / bins
        result[i] = 0.0
        if width > 0:
            parts = minimum(floor((window - low) / width), bins - 1.0)
            counts = zeros(min(bins, n))
            if bins <= n:
                for part in parts:
                    counts[int(part)] += 1
            else:  # Only the bins with a price
                parts, k = sort(parts), 0
                for j in range(n):
                    if j > 0 and parts[j] != parts[j - 1]:
                        k += 1
                    counts[k] += 1
            for count in counts:
                if count > 0:
                    result[i] -= count / n * log2(count / n)
    return result


def detrended_stdev(
    close: Series, length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Detrended Standard Deviation

    The standard deviation from the linear regression line of the period,
    instead of from the average. So a steady trend does not count as
    volatility.

    Sources:
        * [wikipedia](https://en.wikipedia.org/wiki/Residual_sum_of_squares)

    See Also:
        ```stdev``` and ```stderr_bands```

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_lowerbound(length, 1, 20)
    data = v_arrays(length, close)
    if data is None:
        return

    # Calculate
    c = data[0]

    # Offset, Fill, Name and Category
    return finish(
        residual(c, length), f"DSTDEV_{length}", "statistics", close.index,
        offset, kwargs
    )
