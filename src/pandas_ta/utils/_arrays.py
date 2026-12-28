# -*- coding: utf-8 -*-
"""Building blocks for the indicators that calculate with arrays

A window with a missing value has no result. The recursive averages skip a
missing value, so that it does not erase all the following results.
"""
from numba import njit
from numpy import (
    array,
    cumsum,
    empty,
    float64,
    full,
    int64,
    isfinite,
    isnan,
    log,
    maximum,
    nan,
    sqrt,
    where,
    zeros
)
from pandas import DatetimeIndex, Index, Series
from pandas_ta._typing import Any, Array, Float, Int, IntFloat, List
from ._validate import anchor_unit, v_series
from ._windows import (
    nb_distance,
    nb_ordered,
    nb_rolling_highest,
    nb_rolling_linreg,
    nb_rolling_mean,
    nb_rolling_products,
    nb_rolling_quantiles,
    nb_slide
)



def v_arrays(length: Int, *series: Series) -> List[Array] | None:
    """The values of each Series, or None if any of them is missing or has
    less than ```length``` values. They are copies without infinite values."""
    result = []
    for x in series:
        x = v_series(x, max(length, 1))
        if x is None:
            return
        x = array(x.to_numpy(), dtype=float64)
        x[~isfinite(x)] = nan
        result.append(x)
    if any(x.size != result[0].size for x in result):
        raise ValueError("The Series must have the same size")
    return result


def shift(x: Array, n: Int = 1) -> Array:
    result = full(x.size, nan)
    if n < x.size:
        result[n:] = x[:x.size - n]
    return result


def divide(a: Array, b: Array, default: IntFloat = nan) -> Array:
    """```a / b```, or ```default``` if ```b``` is zero"""
    zero = b == 0
    result = a / where(zero, 1.0, b)
    return where(zero & ~isnan(a), default, result)


def first_price(x: Array) -> Float:
    """The first price that is known. Zeros before it are not prices."""
    known = x[~isnan(x) & (x != 0)]
    return known[0] if known.size else nan


def log_ratio(a: Array, b: Array) -> Array:
    """Logarithm of ```a / b```. It is missing if the ratio is not positive,
    i.e. if one of the prices is zero."""
    ratio = divide(a, b)
    return log(where(ratio > 0, ratio, nan))


def sma(x: Array, n: Int) -> Array:
    return nb_rolling_mean(x, n, False)


def total(x: Array, n: Int) -> Array:
    """Sum of each window"""
    return nb_rolling_mean(x, n, False) * n


@njit(cache=True)
def nb_ema(x, n, alpha):
    result = full(x.size, nan)
    count, value = 0, 0.0
    for i in range(x.size):
        if isnan(x[i]):
            continue
        if count < n:
            value += x[i]
            count += 1
            if count == n:
                value /= n
        else:
            value += alpha * (x[i] - value)
        if count == n:
            result[i] = value
    return result


def ema(x: Array, n: Int) -> Array:
    """It starts with the average of the first ```n``` values"""
    return nb_ema(x, n, 2 / (n + 1))


def rma(x: Array, n: Int) -> Array:
    """Wilder's average. It starts with the average of the first ```n```
    values."""
    return nb_ema(x, n, 1 / n)


@njit(cache=True)
def nb_wilder_sum(x, n):
    """Wilder's smoothed sum. Like TA Lib, it starts with the sum of the first
    ```n - 1``` values."""
    result = full(x.size, nan)
    count, value = 0, 0.0
    for i in range(x.size):
        if isnan(x[i]):
            continue
        count += 1
        if count >= n:
            value -= value / n
        value += x[i]
        if count >= n - 1:
            result[i] = value
    return result


@njit(cache=True)
def nb_wilder_rsi(change, n):
    """RSI for the changes of the price, from 0 to 100

    It starts with the average gain and loss of the first ```n``` changes, and
    it is 50 before the price has changed. A bar without a change does not
    change it either: then both averages decrease by the same factor.
    """
    result = full(change.size, nan)
    count, gain, loss, value = 0, 0.0, 0.0, 50.0
    for i in range(change.size):
        x = change[i]
        if isnan(x):
            continue
        up, down = max(x, 0.0), max(-x, 0.0)
        if count < n:
            count += 1
            gain += up / n
            loss += down / n
        else:
            gain += (up - gain) / n
            loss += (down - loss) / n
        if count == n:
            if (x != 0 or i == 0 or isnan(result[i - 1])) and gain + loss > 0:
                value = 100 * gain / (gain + loss)
            result[i] = value
    return result


def highest(x: Array, n: Int) -> Array:
    return nb_rolling_highest(x, n)


def lowest(x: Array, n: Int) -> Array:
    return -nb_rolling_highest(-x, n)


def deviation(x: Array, n: Int, ddof: Int = 0) -> Array:
    """Standard deviation of each window. It is zero if all values are equal,
    whatever the values before the window were."""
    if n <= ddof:
        return full(x.size, nan)
    return sqrt(maximum(nb_rolling_products(x, x, n), 0) / (n - ddof))


def quantile(x: Array, n: Int, q: IntFloat) -> Array:
    return nb_rolling_quantiles(x, n, array([float(q)]))[0]


def linear(x: Array, n: Int) -> Any:
    """Slope and last value of the least squares line of each window"""
    slope, intercept = nb_rolling_linreg(x, n, False)
    return slope, intercept + slope * n


def residual(x: Array, n: Int, parameters: Int = 0) -> Array:
    """Standard deviation from the least squares line of each window, for
    ```n - parameters``` degrees of freedom"""
    slope, _ = nb_rolling_linreg(x, n, False)
    squares = nb_rolling_products(x, x, n) - slope ** 2 * n * (n * n - 1) / 12
    return sqrt(maximum(squares, 0) / (n - parameters))


@njit(cache=True)
def nb_true_range(high, low, close):
    """The first one is ```high - low```"""
    result = high - low
    last = nan
    for i in range(high.size):
        if not isnan(last):
            result[i] = max(result[i], abs(high[i] - last), abs(low[i] - last))
        if not isnan(close[i]):
            last = close[i]
    return result


def wilder_atr(high: Array, low: Array, close: Array, n: Int) -> Array:
    """Average True Range that includes the range of the first bar"""
    return rma(nb_true_range(high, low, close), n)


def wilder_rsi(change: Array, n: Int) -> Array:
    """The RSI for the changes of the price. It is 50 without any change."""
    return nb_wilder_rsi(change, int(n))


def accumulate(x: Array) -> Array:
    """Sum of all the values until each bar. It skips missing values."""
    missing = isnan(x)
    return where(missing, nan, cumsum(where(missing, 0.0, x)))


def groups(index: Index, anchor: str) -> Array:
    """The number of the period of each bar, like the day if ```anchor``` is
    ```"D"```, see ```v_anchor()```. It is the local time of the exchange. All
    bars have the same number if there is no anchor, or no dates."""
    if not anchor or not isinstance(index, DatetimeIndex):
        return zeros(len(index), dtype=int64)
    size, unit = anchor_unit(anchor)
    periods = index.tz_localize(None).to_period(unit).asi8
    return array(periods, dtype=int64) // size


@njit(cache=True)
def nb_quantile(ordered, q):
    """With linear interpolation, of values that are already sorted"""
    position = q * (ordered.size - 1)
    k = int(position)
    if k + 1 >= ordered.size:
        return ordered[-1]
    return ordered[k] + (position - k) * (ordered[k + 1] - ordered[k])


@njit(cache=True)
def nb_rolling_medad(x, n):
    """Median, and median absolute deviation from it, of each window"""
    m = x.size
    medians, deviations = full(m, nan), full(m, nan)
    if not 1 <= n <= m:
        return medians, deviations
    ordered, size = empty(n), 0
    for i in range(m):
        size = nb_slide(ordered, size, x[i - n] if i >= n else nan, x[i])
        if size == n:
            medians[i] = nb_ordered(ordered, 0.5)
            deviations[i] = nb_distance(ordered, medians[i], 0.5)
    return medians, deviations


@njit(cache=True)
def nb_group_sum(group, x):
    """Sum of all the values since the start of each group"""
    result = full(x.size, nan)
    value = 0.0
    for i in range(x.size):
        if i > 0 and group[i] != group[i - 1]:
            value = 0.0
        if not isnan(x[i]):
            value += x[i]
            result[i] = value
    return result


@njit(cache=True)
def nb_least_squares(rows, y):
    """Coefficients of the least squares fit of ```y```, residuals, and the
    first diagonal value of the inverse of ```rows' @ rows```. They are empty
    if the columns of ```rows``` are not independent."""
    m, n = rows.shape
    a = zeros((n, n + 2))
    for k in range(m):
        for i in range(n):
            for j in range(n):
                a[i, j] += rows[k, i] * rows[k, j]
            a[i, n] += rows[k, i] * y[k]
    a[0, n + 1] = 1.0
    size = zeros(n)
    for i in range(n):
        size[i] = a[i, i]
    for i in range(n):
        if not a[i, i] > 1e-10 * size[i]:
            return full(n, nan), full(m, nan), nan
        for k in range(i + 1, n):
            factor = a[k, i] / a[i, i]
            for j in range(i, n + 2):
                a[k, j] -= factor * a[i, j]
    for i in range(n - 1, -1, -1):
        for j in (n, n + 1):
            for k in range(i + 1, n):
                a[i, j] -= a[i, k] * a[k, j]
            a[i, j] /= a[i, i]
    fit = a[:, n].copy()
    rest = zeros(m)
    for k in range(m):
        rest[k] = y[k]
        for i in range(n):
            rest[k] -= rows[k, i] * fit[i]
    return fit, rest, a[0, n + 1]
