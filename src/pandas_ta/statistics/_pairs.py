# -*- coding: utf-8 -*-
# Adapted from Wickra (MIT License), rewritten in Python with changes. See
# THIRD_PARTY_LICENSES.
"""Rolling statistics of two Series from the R community"""
from numba import njit
from numpy import (
    clip,
    flatnonzero,
    full,
    isnan,
    log,
    nan,
    ones,
    sign,
    sqrt,
    where,
    zeros
)
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import v_lowerbound, v_pos_default
from pandas_ta.utils._arrays import (
    deviation,
    divide,
    nb_least_squares,
    shift,
    sma,
    v_arrays,
    wilder_rsi
)
from pandas_ta.utils._pivots import on_valid
from pandas_ta.utils._result import finish

__all__ = [
    "cointegration",
    "comove",
    "granger",
    "kalman_hedge",
    "kendall",
    "lead_lag",
    "pair_distance",
    "rel_strength",
    "spearman",
    "spread_bbands",
    "spread_hurst",
    "spread_reversion",
    "spread_vratio",
    "spread_zscore",
]


def cointegration(
    close: Series, benchmark: Series, length: Int = None, lags: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Cointegration

    Tests if the difference of two prices returns to its average. It is the
    test of Engle and Granger for each period: a linear regression gives the
    ratio of the hedge, and the Augmented Dickey-Fuller statistic of the
    difference is the more negative, the more reliably it returns. A value
    below about ```-3.3``` is significant at 5% if the period is long.

    Sources:
        * Robert F. Engle and C. W. J. Granger, "Co-Integration and Error
          Correction: Representation, Estimation, and Testing", 1987

    Parameters:
        close (pd.Series): ```close``` Series
        benchmark (pd.Series): ```close``` of the other asset
        length (int): The period. Default: ```40```
        lags (int): Number of previous changes in the test, up to (length - 4)
            / 2. Default: ```1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns: Ratio of the hedge, the difference that is
            left, and the statistic
    """
    # Validate
    length = v_lowerbound(length, 5, 40)
    lags = v_pos_default(lags, 1)
    data = v_arrays(length, close, benchmark)
    if data is None:
        return

    # Calculate
    c, b = data
    lags = min(lags, (length - 4) // 2)
    ratio, spread, statistic = nb_cointegration(c, b, length, lags)

    # Offset, Fill, Name and Category
    data = {
        f"COINTr_{length}_{lags}": ratio,
        f"COINTs_{length}_{lags}": spread,
        f"COINT_{length}_{lags}": statistic
    }
    return finish(
        data, f"COINT_{length}_{lags}", "statistics", close.index, offset,
        kwargs
    )


@njit(cache=True)
def nb_regression(y, x):
    """Slope of the regression line, and the distances from it"""
    dx, dy = x - x.mean(), y - y.mean()
    squares = (dx * dx).sum()
    slope = (dx * dy).sum() / squares if squares > 0 else 0.0
    return slope, dy - slope * dx


@njit(cache=True)
def nb_cointegration(y, x, n, lags):
    m = y.size
    ratio, spread, statistic = full(m, nan), full(m, nan), full(m, nan)
    count = n - lags - 1
    rows, change = zeros((count, lags + 1)), zeros(count)
    for end in range(n, m + 1):
        slope, rest = nb_regression(y[end - n:end], x[end - n:end])
        if isnan(rest[0]):
            continue
        ratio[end - 1], spread[end - 1] = slope, rest[-1]
        for k in range(count):
            i = k + lags + 1
            change[k], rows[k, 0] = rest[i] - rest[i - 1], rest[i - 1]
            for lag in range(1, lags + 1):
                rows[k, lag] = rest[i - lag] - rest[i - lag - 1]
        fit, left, inverse = nb_least_squares(rows, change)
        error = (left ** 2).sum() / (count - lags - 1) * inverse
        if error > 0:
            statistic[end - 1] = fit[0] / sqrt(error)
    return ratio, spread, statistic


def comove(
    close: Series, benchmark: Series, length: Int = None, offset: Int = None,
    **kwargs: DictLike
) -> DataFrame:
    """Covariance and Correlation of Changes

    How the changes of two prices from bar to bar belong together. Unlike
    ```correl```, it does not depend on both having a trend.

    Sources:
        * [wikipedia](https://en.wikipedia.org/wiki/Covariance)

    See Also:
        ```correl``` and ```beta```

    Parameters:
        close (pd.Series): ```close``` Series
        benchmark (pd.Series): ```close``` of the other asset
        length (int): The period. Default: ```20```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: Covariance, and correlation from ```-1``` to
            ```1```
    """
    # Validate
    length = v_lowerbound(length, 1, 20)
    data = v_arrays(length+1, close, benchmark)
    if data is None:
        return

    # Calculate
    c, b = data
    x, y = c - shift(c), b - shift(b)
    missing = isnan(x + y)
    x, y = where(missing, nan, x), where(missing, nan, y)
    covariance = sma(x * y, length) - sma(x, length) * sma(y, length)
    scale = deviation(x, length) * deviation(y, length)
    correlation = clip(divide(covariance, scale, 0), -1, 1)

    # Offset, Fill, Name and Category
    data = {
        f"COV_{length}": covariance,
        f"CCORR_{length}": correlation
    }
    return finish(
        data, f"COMOVE_{length}", "statistics", close.index, offset, kwargs
    )


def granger(
    close: Series, benchmark: Series, length: Int = None, lags: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Granger Causality

    If the previous prices of the other asset help to forecast this one: the F
    statistic that compares the regression with them and the one that only uses
    the previous prices of this asset. A large value, for example above ```4```
    with one lag, means that the other one leads. Use it with returns.

    Sources:
        * C. W. J. Granger, "Investigating Causal Relations by Econometric
          Models and Cross-spectral Methods", 1969

    Parameters:
        close (pd.Series): ```close``` Series
        benchmark (pd.Series): ```close``` of the other asset
        length (int): The period. Default: ```60```
        lags (int): Number of previous prices, up to (length - 2) / 3. Default:
            ```1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_lowerbound(length, 5, 60)
    lags = v_pos_default(lags, 1)
    data = v_arrays(length, close, benchmark)
    if data is None:
        return

    # Calculate
    c, b = data
    lags = max(min(lags, (length - 2) // 3), 1)
    result = nb_granger(c, b, length, lags)

    # Offset, Fill, Name and Category
    return finish(
        result, f"GRANGER_{length}_{lags}", "statistics", close.index, offset,
        kwargs
    )


@njit(cache=True)
def nb_granger(y, x, n, lags):
    result = full(y.size, nan)
    count = n - lags
    rows, target = ones((count, 2 * lags + 1)), zeros(count)
    for end in range(n, y.size + 1):
        a, b = y[end - n:end], x[end - n:end]
        a, b = a - a.mean(), b - b.mean()  # The result remains the same
        for k in range(count):
            target[k] = a[k + lags]
            for lag in range(1, lags + 1):
                rows[k, lag] = a[k + lags - lag]
                rows[k, lags + lag] = b[k + lags - lag]
        less = (nb_least_squares(rows[:, :lags + 1], target)[1] ** 2).sum()
        more = (nb_least_squares(rows, target)[1] ** 2).sum()
        if more > 0:
            f = (less - more) / lags / (more / (count - 2 * lags - 1))
            result[end - 1] = max(f, 0.0)
    return result


def kalman_hedge(
    close: Series, benchmark: Series, delta: IntFloat = None,
    noise: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Kalman Filter Hedge Ratio

    The ratio between two prices, and their difference, as a Kalman filter
    estimates them with each new bar. Unlike a regression of a period, no bars
    drop out of it.

    Sources:
        * Ernest P. Chan, "Algorithmic Trading: Winning Strategies and
          Their Rationale", 2013

    Parameters:
        close (pd.Series): ```close``` Series
        benchmark (pd.Series): ```close``` of the other asset
        delta (float): How fast the ratio can change, less than 1. Default:
            ```0.01```
        noise (float): Variance of the prices around the forecast. The prices
            are divided by the first ones for this. Default: ```0.001```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns: The ratio, the price if the other one is
            zero, and the error of the forecast that was made before the bar
    """
    # Validate
    delta = v_pos_default(delta, 0.01)
    noise = v_pos_default(noise, 0.001)
    data = v_arrays(1, close, benchmark)
    if data is None:
        return

    # Calculate
    c, b = data
    delta = delta if delta < 1 else 0.01
    valid = flatnonzero((c > 0) & (b > 0))
    if not valid.size:
        return
    y0, x0 = c[valid[0]], b[valid[0]]
    ratio, base, error = on_valid(
        nb_kalman_hedge, c / y0, b / x0, args=(delta, noise)
    )

    # Offset, Fill, Name and Category
    data = {
        f"KHR_{delta}_{noise}": ratio * y0 / x0,
        f"KHRi_{delta}_{noise}": base * y0,
        f"KHRs_{delta}_{noise}": error * y0
    }
    return finish(
        data, f"KHR_{delta}_{noise}", "statistics", close.index, offset, kwargs
    )


@njit(cache=True)
def nb_kalman_hedge(y, x, delta, noise):
    m = y.size
    ratio, base, error = full(m, nan), full(m, nan), full(m, nan)
    slope = level = p00 = p01 = p11 = 0.0
    step = delta / (1 - delta)
    for i in range(m):
        if i > 0:
            p00, p11 = p00 + step, p11 + step
        error[i] = y[i] - slope * x[i] - level
        a, b = p00 * x[i] + p01, p01 * x[i] + p11
        variance = a * x[i] + b + noise
        slope += a / variance * error[i]
        level += b / variance * error[i]
        p00, p01, p11 = (
            p00 - a * a / variance, p01 - a * b / variance,
            p11 - b * b / variance
        )
        ratio[i], base[i] = slope, level
    return ratio, base, error


def kendall(
    close: Series, benchmark: Series, length: Int = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Kendall's Tau

    The correlation of two Series that only counts how often both go in the
    same direction between any two bars of the period, from ```-1``` to
    ```1```.

    Sources:
        * M. G. Kendall, "A New Measure of Rank Correlation", 1938

    See Also:
        ```correl``` and ```spearman```

    Parameters:
        close (pd.Series): ```close``` Series
        benchmark (pd.Series): The other Series, for example a benchmark
        length (int): The period. Default: ```20```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_lowerbound(length, 1, 20)
    data = v_arrays(length, close, benchmark)
    if data is None:
        return

    # Calculate
    c, b = data
    result = nb_kendall(c, b, length)

    # Offset, Fill, Name and Category
    return finish(
        result, f"KENDALL_{length}", "statistics", close.index, offset, kwargs
    )


@njit(cache=True)
def nb_kendall(x, y, n):
    result = full(x.size, nan)
    for end in range(n, x.size + 1):
        a, b = x[end - n:end], y[end - n:end]
        if isnan(a).any() or isnan(b).any():
            continue
        both = first = second = 0.0
        for i in range(1, n):
            for j in range(i):
                p, q = sign(a[i] - a[j]), sign(b[i] - b[j])
                both += p * q
                first += p * p
                second += q * q
        result[end - 1] = 0.0
        if first * second > 0:
            result[end - 1] = both / sqrt(first * second)
    return result


def lead_lag(
    close: Series, benchmark: Series, length: Int = None, lags: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Lead-Lag Correlation

    Finds the number of bars between two Series with the largest correlation.
    The one of ```close``` ends ```lags``` bars ago, so that no later bars are
    used. Use it with returns.

    Sources:
        * [wikipedia](https://en.wikipedia.org/wiki/Cross-correlation)

    Parameters:
        close (pd.Series): ```close``` Series
        benchmark (pd.Series): The other Series, for example a benchmark
        length (int): The period. Default: ```20```
        lags (int): The largest number of bars. Default: ```10```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: Number of bars that the other Series is
            behind, which is negative if it leads, and the correlation
    """
    # Validate
    length = v_lowerbound(length, 2, 20)
    lags = v_pos_default(lags, 10)
    data = v_arrays(length+2*lags, close, benchmark)
    if data is None:
        return

    # Calculate
    c, b = data
    lag, correlation = nb_lead_lag(c, b, length, lags)

    # Offset, Fill, Name and Category
    data = {
        f"LEADLAG_{length}_{lags}": lag,
        f"LEADLAGc_{length}_{lags}": correlation
    }
    return finish(
        data, f"LEADLAG_{length}_{lags}", "statistics", close.index, offset,
        kwargs
    )


@njit(cache=True)
def nb_lead_lag(x, y, n, lags):
    m = x.size
    result, correlation = full(m, nan), full(m, nan)
    for i in range(n + 2 * lags - 1, m):
        start = i - lags - n + 1
        a = x[start:start + n]
        a = a - a.mean()
        if isnan(a[0]) or isnan(y[start - lags:i + 1]).any():
            continue
        best, position = 0.0, 0
        squares = (a * a).sum()
        for k in range(2 * lags + 1):  # 0, -1, 1, -2, 2 ...
            lag = -(k + 1) // 2 if k % 2 else k // 2
            b = y[start + lag:start + lag + n]
            b = b - b.mean()
            scale = squares * (b * b).sum()
            value = (a * b).sum() / sqrt(scale) if scale > 0 else 0.0
            if abs(value) > abs(best) + 1e-12:
                best, position = value, lag
        result[i], correlation[i] = position, best
    return result, correlation


def pair_distance(
    close: Series, benchmark: Series, length: Int = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Pair Distance

    The sum of the squares of the differences of two prices, both divided by
    the first price of the period. Pairs with a small distance have moved
    together.

    Sources:
        * Evan Gatev, William N. Goetzmann, K. Geert Rouwenhorst, "Pairs
          Trading: Performance of a Relative-Value Arbitrage Rule", 2006

    Parameters:
        close (pd.Series): ```close``` Series
        benchmark (pd.Series): ```close``` of the other asset
        length (int): The period. Default: ```20```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_lowerbound(length, 1, 20)
    data = v_arrays(length, close, benchmark)
    if data is None:
        return

    # Calculate
    c, b = data
    result = nb_pair_distance(c, b, length)

    # Offset, Fill, Name and Category
    return finish(
        result, f"PAIRD_{length}", "statistics", close.index, offset, kwargs
    )


@njit(cache=True)
def nb_pair_distance(x, y, n):
    result = full(x.size, nan)
    for end in range(n, x.size + 1):
        a, b = x[end - n:end], y[end - n:end]
        if a[0] != 0 and b[0] != 0:
            result[end - 1] = ((a / a[0] - b / b[0]) ** 2).sum()
    return result


def rel_strength(
    close: Series, benchmark: Series, length: Int = None,
    ma_length: Int = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Relative Strength of Two Assets

    The price divided by the one of a benchmark, its average, and its RSI. A
    rising ratio means that the asset does better than the benchmark.

    Sources:
        * [StockCharts](https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-indicators/price-relative-relative-strength)

    Parameters:
        close (pd.Series): ```close``` Series
        benchmark (pd.Series): ```close``` of the benchmark
        length (int): The period of the RSI. Default: ```14```
        ma_length (int): The period of the average. Default: ```14```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns: Ratio, average, and RSI
    """
    # Validate
    length = v_lowerbound(length, 1, 14)
    ma_length = v_pos_default(ma_length, 14)
    data = v_arrays(length, close, benchmark)
    if data is None:
        return

    # Calculate
    c, b = data
    ratio = divide(c, b)

    # Offset, Fill, Name and Category
    data = {
        f"RELS_{length}_{ma_length}": ratio,
        f"RELSma_{length}_{ma_length}": sma(ratio, ma_length),
        f"RELSrsi_{length}_{ma_length}": wilder_rsi(ratio - shift(ratio), length)
    }
    return finish(
        data, f"RELS_{length}_{ma_length}", "statistics", close.index, offset,
        kwargs
    )


def spearman(
    close: Series, benchmark: Series, length: Int = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Spearman's Rank Correlation

    The correlation of the ranks of the values of two Series in the period,
    from ```-1``` to ```1```. A few extreme values do not change it much.

    Sources:
        * C. Spearman, "The Proof and Measurement of Association between
          Two Things", 1904

    See Also:
        ```correl``` and ```kendall```

    Parameters:
        close (pd.Series): ```close``` Series
        benchmark (pd.Series): The other Series, for example a benchmark
        length (int): The period. Default: ```20```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_lowerbound(length, 1, 20)
    data = v_arrays(length, close, benchmark)
    if data is None:
        return

    # Calculate
    c, b = data
    result = nb_spearman(c, b, length)

    # Offset, Fill, Name and Category
    return finish(
        result, f"SPEARMAN_{length}", "statistics", close.index, offset, kwargs
    )


@njit(cache=True)
def nb_ranks(x):
    """Ranks around zero, with the average rank for equal values"""
    result = zeros(x.size)
    for i in range(x.size):
        for j in range(x.size):
            result[i] += sign(x[i] - x[j]) / 2
    return result


@njit(cache=True)
def nb_spearman(x, y, n):
    result = full(x.size, nan)
    for end in range(n, x.size + 1):
        a, b = nb_ranks(x[end - n:end]), nb_ranks(y[end - n:end])
        scale = (a * a).sum() * (b * b).sum()
        if not isnan(scale):
            result[end - 1] = 0.0
            if scale > 0:
                result[end - 1] = (a * b).sum() / sqrt(scale)
    return result


def spread_bbands(
    close: Series, benchmark: Series, length: Int = None, std: IntFloat = None,
    ratio: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Spread Bollinger Bands

    Bollinger Bands of the difference of two prices.

    Sources:
        * Ernest P. Chan, "Algorithmic Trading: Winning Strategies and
          Their Rationale", 2013

    Parameters:
        close (pd.Series): ```close``` Series
        benchmark (pd.Series): ```close``` of the other asset
        length (int): The period. Default: ```20```
        std (float): Number of standard deviations. Default: ```2.0```
        ratio (float): The other price is multiplied by it. Default: ```1.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 4 columns: Lower band, average, upper band, and the
            position of the difference between the bands
    """
    # Validate
    length = v_lowerbound(length, 1, 20)
    std = v_pos_default(std, 2.0)
    ratio = v_pos_default(ratio, 1.0)
    data = v_arrays(length, close, benchmark)
    if data is None:
        return

    # Calculate
    c, b = data
    spread = c - ratio * b
    middle, width = sma(spread, length), std * deviation(spread, length)
    lower, upper = middle - width, middle + width

    # Offset, Fill, Name and Category
    data = {
        f"SPBBl_{length}_{std}": lower,
        f"SPBBm_{length}_{std}": middle,
        f"SPBBu_{length}_{std}": upper,
        f"SPBBp_{length}_{std}": divide(spread - lower, upper - lower, 0.5)
    }
    return finish(
        data, f"SPBB_{length}_{std}", "statistics", close.index, offset, kwargs
    )


def spread_hurst(
    close: Series, benchmark: Series, length: Int = None,
    ratio: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Spread Hurst Exponent

    If the difference of two prices returns to its average (below ```0.5```),
    has a trend (above ```0.5```), or is a random walk, from how fast the
    variance of its changes grows with their number of bars.

    Sources:
        * Ernest P. Chan, "Algorithmic Trading: Winning Strategies and
          Their Rationale", 2013

    See Also:
        ```hurst```

    Parameters:
        close (pd.Series): ```close``` Series
        benchmark (pd.Series): ```close``` of the other asset
        length (int): The period. Default: ```60```
        ratio (float): The other price is multiplied by it. Default: ```1.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. From ```0``` to ```1```
    """
    # Validate
    length = v_lowerbound(length, 7, 60)
    ratio = v_pos_default(ratio, 1.0)
    data = v_arrays(length, close, benchmark)
    if data is None:
        return

    # Calculate
    c, b = data
    result = nb_spread_hurst(c - ratio * b, length)

    # Offset, Fill, Name and Category
    return finish(
        result, f"SPHURST_{length}", "statistics", close.index, offset, kwargs
    )


@njit(cache=True)
def nb_spread_hurst(spread, n):
    result = full(spread.size, nan)
    lags = max(n // 4, 2)
    for end in range(n, spread.size + 1):
        window = spread[end - n:end]
        if isnan(window).any():
            continue
        x, y, count = zeros(lags), zeros(lags), 0
        for lag in range(1, lags + 1):
            variance = ((window[lag:] - window[:-lag]) ** 2).mean()
            if variance > 0:
                x[count], y[count] = log(lag), log(variance)
                count += 1
        if count > 1:
            slope = nb_regression(y[:count], x[:count])[0]
            result[end - 1] = min(max(slope / 2, 0.0), 1.0)
    return result


def spread_reversion(
    close: Series, benchmark: Series, length: Int = None,
    ratio: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Spread Mean Reversion

    How fast the difference of two prices returns to its average: the
    regression of the difference of each bar with the one before, and the bars
    that it takes until half of the distance is left.

    Sources:
        * Ernest P. Chan, "Algorithmic Trading: Winning Strategies and
          Their Rationale", 2013

    Parameters:
        close (pd.Series): ```close``` Series
        benchmark (pd.Series): ```close``` of the other asset
        length (int): The period. Default: ```60```
        ratio (float): The other price is multiplied by it. Default: ```1.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: Coefficient, which is 1 for a random walk,
            and half-life in bars, which is empty if the difference does not
            return
    """
    # Validate
    length = v_lowerbound(length, 3, 60)
    ratio = v_pos_default(ratio, 1.0)
    data = v_arrays(length, close, benchmark)
    if data is None:
        return

    # Calculate
    c, b = data
    coefficient = nb_first_order(c - ratio * b, length)
    speed = where(coefficient < 1, 1 - coefficient, nan)

    # Offset, Fill, Name and Category
    data = {
        f"SPAR_{length}": coefficient,
        f"SPHL_{length}": log(2) / speed
    }
    return finish(data, f"SPAR_{length}", "statistics", close.index, offset, kwargs)


@njit(cache=True)
def nb_first_order(spread, n):
    result = full(spread.size, nan)
    for end in range(n, spread.size + 1):
        window = spread[end - n:end]
        if window[:-1].min() < window[:-1].max():
            result[end - 1] = nb_regression(window[1:], window[:-1])[0]
    return result


def spread_vratio(
    close: Series, benchmark: Series, length: Int = None, lag: Int = None,
    ratio: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Spread Variance Ratio

    Andrew Lo and Craig MacKinlay's test for the difference of two prices: the
    variance of its changes over some bars, divided by the variance of the ones
    of one bar and their number. It is ```1``` for a random walk, less if the
    difference returns to its average, and more if it has a trend.

    Sources:
        * Andrew W. Lo and A. Craig MacKinlay, "Stock Market Prices Do Not
          Follow Random Walks: Evidence from a Simple Specification Test",
          1988

    Parameters:
        close (pd.Series): ```close``` Series
        benchmark (pd.Series): ```close``` of the other asset
        length (int): The period. Default: ```60```
        lag (int): Number of bars of the larger changes, less than length - 1.
            Default: ```2```
        ratio (float): The other price is multiplied by it. Default: ```1.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is empty if the difference does not change
    """
    # Validate
    length = v_lowerbound(length, 5, 60)
    lag = v_lowerbound(lag, 1, 2)
    ratio = v_pos_default(ratio, 1.0)
    data = v_arrays(length, close, benchmark)
    if data is None:
        return

    # Calculate
    c, b = data
    lag = lag if lag < length - 1 else 2
    result = nb_variance_ratio(c - ratio * b, length, lag)

    # Offset, Fill, Name and Category
    return finish(
        result, f"SPVR_{length}_{lag}", "statistics", close.index, offset,
        kwargs
    )


@njit(cache=True)
def nb_variance_ratio(spread, n, lag):
    result = full(spread.size, nan)
    for end in range(n, spread.size + 1):
        window = spread[end - n:end]
        change = window[1:] - window[:-1]
        mean = change.mean()
        variance = ((change - mean) ** 2).mean()
        if variance > 0:
            larger = window[lag:] - window[:-lag] - lag * mean
            result[end - 1] = (larger ** 2).mean() / (lag * variance)
    return result


def spread_zscore(
    close: Series, benchmark: Series, length: Int = None, z_length: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Spread Z-Score

    How many standard deviations the logarithm of a price is away from what the
    one of the other asset lets expect. The ratio between them is the slope of
    the regression of the period.

    Sources:
        * Ernest P. Chan, "Algorithmic Trading: Winning Strategies and
          Their Rationale", 2013

    Parameters:
        close (pd.Series): ```close``` Series
        benchmark (pd.Series): ```close``` of the other asset
        length (int): The period of the regression. Default: ```20```
        z_length (int): The period of the average and the standard deviation,
            up to length. Default: ```20```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is 0 if the difference does not change
    """
    # Validate
    length = v_lowerbound(length, 1, 20)
    z_length = v_lowerbound(z_length, 1, 20)
    data = v_arrays(length, close, benchmark)
    if data is None:
        return

    # Calculate
    c, b = data
    z_length = min(z_length, length)
    y, x = log(where(c > 0, c, nan)), log(where(b > 0, b, nan))
    result = nb_spread_zscore(y, x, length, z_length)

    # Offset, Fill, Name and Category
    return finish(
        result, f"SPZ_{length}_{z_length}", "statistics", close.index, offset,
        kwargs
    )


@njit(cache=True)
def nb_spread_zscore(y, x, n, last):
    result = full(y.size, nan)
    for end in range(n, y.size + 1):
        rest = nb_regression(y[end - n:end], x[end - n:end])[1][n - last:]
        scale = rest.std()
        if scale > 0:
            result[end - 1] = (rest[-1] - rest.mean()) / scale
        elif scale == 0:
            result[end - 1] = 0.0
    return result
