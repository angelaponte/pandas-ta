# -*- coding: utf-8 -*-
"""Calculations over windows of an array, for the indicators. The results have
the size of ```x```, and a window with a missing value has no result."""
from numba import njit
from numpy import (
    asarray,
    correlate,
    empty,
    float64,
    full,
    int64,
    isfinite,
    isnan,
    nan,
    where
)
from pandas_ta._typing import Array



def finite(x: Array) -> Array:
    """Infinite values are missing values, like in the windows of pandas"""
    return x if isfinite(x).all() else where(isfinite(x), x, nan)


def v_sizes(x: Array, *others: Array) -> None:
    """Compiled loops do not check whether a position exists, so the others
    may not be shorter than ```x```"""
    if any(other.size < x.size for other in others):
        raise ValueError("The Series must have the same size")


def rolling_dot(x: Array, w: Array) -> Array:
    """The sum of each window multiplied by the weights ```w```"""
    w = asarray(w, dtype=float64)
    result = full(x.size, nan)
    if 0 < w.size <= x.size:
        result[w.size - 1:] = correlate(x, w, "valid")
    return result


@njit(cache=True)
def nb_rolling_extreme(x, n, largest):
    """Position of the largest (or smallest) value of the last ```n``` values,
    or of the most recent one if some are equal.

    ```queue``` has the candidates: a value is dropped once there is a more
    recent one that is not smaller. So each value is only handled once,
    whatever the size of the window.
    """
    m = x.size
    result, queue = full(m, nan), empty(m, dtype=int64)
    if not 1 <= n <= m:
        return result
    head = tail = 0
    missing = -n  # The last one
    for i in range(m):
        if isnan(x[i]):
            missing, head, tail = i, 0, 0
            continue
        while tail > head and (
            x[queue[tail - 1]] <= x[i] if largest else x[queue[tail - 1]] >= x[i]
        ):
            tail -= 1
        queue[tail] = i
        tail += 1
        if queue[head] <= i - n:
            head += 1
        if i >= n - 1 and missing <= i - n:
            result[i] = queue[head]
    return result


@njit(cache=True)
def nb_rolling_mean(x, n, weighted):
    """Mean of each window. If ```weighted```, the oldest value of the window
    has a weight of ```1``` and the most recent one of ```n```.

    It adds the values from the start of the window until ```b```, a multiple
    of ```n```, and the ones from ```b``` until its end. See
    ```nb_rolling_linreg()```. The values are relative to the one of ```b```,
    so the mean of equal values is exactly that value.
    """
    m = x.size
    result = full(m, nan)
    if not 1 <= n <= m:  # No window, so no memory for one either
        return result
    right, right_weighted = empty(n), empty(n)
    weights = 0.5 * n * (n + 1) if weighted else n
    for b in range(0, m, n):
        base = x[b] if isfinite(x[b]) else 0.0
        s = sw = 0.0
        for k in range(min(n, m - b)):
            v = x[b + k] - base
            s += v
            if k > 0:  # 0 * inf is not a number
                sw += k * v
            right[k], right_weighted[k] = s, sw

        # The window starts at b - k. A value at b - j has a weight of
        # k - j + 1, so that each new value adds the sum to the weighted sum.
        s = sw = 0.0
        for k in range(min(n, b + 1)):
            if k > 0:
                s += x[b - k] - base
                sw += s
            end = b - k + n - 1
            if end >= m:
                continue
            r = n - 1 - k
            if weighted:
                total = sw + right_weighted[r] + (k + 1) * right[r]
            else:
                total = s + right[r]
            result[end] = base + total / weights
    return result


@njit(cache=True)
def nb_rolling_mad(x, n, min_periods):
    """Mean absolute deviation from the mean. The first windows are shorter if
    ```min_periods``` is less than ```n```."""
    m = x.size
    result = full(m, nan)
    for i in range(max(min_periods, 1) - 1, m):
        start = max(0, i - n + 1)
        size, total = i + 1 - start, 0.0
        for j in range(start, i + 1):
            total += x[j]
        average, total = total / size, 0.0
        for j in range(start, i + 1):
            total += abs(x[j] - average)
        result[i] = total / size
    return result


@njit(cache=True)
def nb_rolling_rank(x, n):
    """Percentage of the ```n``` previous values that are less than each value"""
    m = x.size
    result = full(m, nan)
    if n < 1:
        return result
    for i in range(n, m):
        count = 0
        for j in range(i - n, i):
            count += x[j] < x[i]
        result[i] = 100 * (count / n)
    return result


@njit(cache=True, error_model="numpy")
def nb_rolling_linreg(y, n, correlation):
    """Least squares line of each window: ```slope * x + intercept``` for
    ```x``` from ```1``` to ```n```. Or if ```correlation```, Pearson's
    correlation with ```x``` in the first array.

    Each window has exactly one bar ```b``` that is a multiple of ```n```. The
    sums of a window are the sums from its start until ```b```, which are
    calculated backwards from ```b```, plus the ones from ```b``` until its
    end. So there are two additions per bar whatever the length is, and, other
    than with running sums, nothing is subtracted: errors do not add up, and a
    value has no effect after it leaves the window.
    """
    m = y.size
    slopes, intercepts = full(m, nan), full(m, nan)
    if not 1 <= n <= m:
        return slopes, intercepts
    x_sum = 0.5 * n * (n + 1)
    x2_sum = x_sum * (2 * n + 1) / 3
    divisor = n * x2_sum - x_sum * x_sum

    # Sums of y, t * y and y * y from b until b + k, where t = 0 is the bar b
    right = empty((n, 3))
    for b in range(0, m, n):
        base = y[b]  # Relative to a value of the window, for the precision
        s = sx = s2 = 0.0
        for k in range(min(n, m - b)):
            v = y[b + k] - base
            s += v
            sx += k * v
            s2 += v * v
            right[k, 0], right[k, 1], right[k, 2] = s, sx, s2

        s = sx = s2 = 0.0
        for k in range(min(n, b + 1)):  # The window starts at b - k
            if k > 0:
                v = y[b - k] - base
                s += v
                sx -= k * v
                s2 += v * v
            end = b - k + n - 1
            if end >= m:
                continue
            y_sum = s + right[n - 1 - k, 0]
            xy_sum = sx + right[n - 1 - k, 1] + (k + 1) * y_sum
            covariance = n * xy_sum - x_sum * y_sum
            if correlation:
                y2_sum = s2 + right[n - 1 - k, 2]
                variance = divisor * (n * y2_sum - y_sum * y_sum)
                if variance <= 0:  # The values are equal
                    slopes[end] = 0.0
                else:
                    slopes[end] = covariance / variance ** 0.5
            else:
                slopes[end] = covariance / divisor
                intercepts[end] = base \
                    + (y_sum * x2_sum - x_sum * xy_sum) / divisor
    return slopes, intercepts
