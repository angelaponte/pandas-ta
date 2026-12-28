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
    inf,
    int64,
    isfinite,
    isnan,
    nan,
    searchsorted,
    where,
    zeros
)
from pandas import Series
from pandas_ta._typing import Array, Int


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


def rolling_sum(x: Series, n: Int, min_periods: Int = None) -> Series:
    """The same as ```x.rolling(n, min_periods).sum()```, but the values that
    have left the window do not leave rounding errors in it: the sum of zeros
    is exactly zero, so a division by it can be recognized."""
    min_periods = n if min_periods is None else min_periods
    if min_periods > n:
        raise ValueError(f"min_periods {min_periods} must be <= {n}")
    values = finite(x.to_numpy(dtype=float64))
    return Series(nb_rolling_sums(values, int(n), int(min_periods)), x.index)


def rolling_moments(x: Series, n: Int, min_periods: Int = None) -> Array:
    """The rows of ```nb_rolling_moments()```: number of values, average, and
    the sums of the second, third and fourth power of the differences"""
    min_periods = n if min_periods is None else min_periods
    if min_periods > n:
        raise ValueError(f"min_periods {min_periods} must be <= {n}")
    values = finite(x.to_numpy(dtype=float64))
    return nb_rolling_moments(values, int(n), int(min_periods))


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
def nb_rolling_highest(x, n):
    """The largest value of each window

    A window has the end of one block of ```n``` values and the start of the
    next one. ```ends``` has the largest value from each position of the
    previous block until its end. So there are three comparisons for each
    value, whatever the size of the window (van Herk, 1992).
    """
    result = full(x.size, nan)
    if not 1 <= n <= x.size:
        return result
    ends = full(n + 1, -inf)
    for start in range(0, x.size, n):
        stop = min(start + n, x.size)
        best = -inf  # It stays missing after a missing value
        for i in range(start, stop):
            if not (best >= x[i] or isnan(best)):
                best = x[i]
            if i >= n - 1:
                last = ends[i - start + 1]
                result[i] = best if best >= last or isnan(best) else last
        best = -inf
        for i in range(stop - 1, start - 1, -1):
            if not (best >= x[i] or isnan(best)):
                best = x[i]
            ends[i - start] = best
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
            total += x[j] - x[start]  # So the mean of equal values is exact
        average, total = x[start] + total / size, 0.0
        for j in range(start, i + 1):
            total += abs(x[j] - average)
        result[i] = total / size
    return result


@njit(cache=True)
def nb_rolling_rank(x, n):
    """Percentage of the ```n``` previous values that are less than each value.
    It is missing if one of them is."""
    m = x.size
    result = full(m, nan)
    if n < 1:
        return result
    valid = 0  # How many of the last values are not missing
    for i in range(m):
        valid = 0 if isnan(x[i]) else valid + 1
        if valid <= n:
            continue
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


@njit(cache=True)
def nb_slide(ordered, size, old, new):
    """Replaces ```old``` by ```new``` in the first ```size``` values of
    ```ordered```, which stay sorted. Missing values are not in there. Only the
    values between both move, so a window does not have to be sorted again for
    each bar. Returns the new size."""
    if isnan(old):
        if isnan(new):
            return size
        i, size = size, size + 1
    else:
        i = searchsorted(ordered[:size], old)
        if isnan(new):
            for j in range(i, size - 1):
                ordered[j] = ordered[j + 1]
            return size - 1
    # The value at ```i``` is replaced
    if i + 1 < size and ordered[i + 1] < new:
        last = i + searchsorted(ordered[i + 1:size], new)
        for j in range(i, last):
            ordered[j] = ordered[j + 1]
        ordered[last] = new
    elif i > 0 and ordered[i - 1] > new:
        first = searchsorted(ordered[:i], new)
        for j in range(i, first, -1):
            ordered[j] = ordered[j - 1]
        ordered[first] = new
    else:
        ordered[i] = new
    return size


@njit(cache=True)
def nb_ordered(ordered, q):
    """Quantile with linear interpolation of values that are sorted"""
    position = q * (ordered.size - 1)
    k = int(position)
    if k + 1 >= ordered.size:
        return ordered[-1]
    return ordered[k] + (position - k) * (ordered[k + 1] - ordered[k])


@njit(cache=True)
def nb_nearest(ordered, center, k):
    """The distance from ```center``` of the k-th nearest value, from
    ```0```. The nearest ones are next to each other in a sorted window, so it
    is enough to find where they begin."""
    n = ordered.size
    low, high = 0, n - k - 1
    while low < high:
        middle = (low + high) // 2
        if center - ordered[middle] > ordered[middle + k + 1] - center:
            low = middle + 1
        else:
            high = middle
    return max(center - ordered[low], ordered[low + k] - center)


@njit(cache=True)
def nb_distance(ordered, center, q):
    """Quantile of the distances from ```center```"""
    position = q * (ordered.size - 1)
    k = int(position)
    first = nb_nearest(ordered, center, k)
    if k + 1 >= ordered.size:
        return first
    return first + (position - k) * (nb_nearest(ordered, center, k + 1) - first)


@njit(cache=True)
def nb_rolling_quantiles(x, n, quantiles):
    """A row for each of the ```quantiles```, with linear interpolation"""
    m = x.size
    result = full((quantiles.size, m), nan)
    if not 1 <= n <= m:
        return result
    ordered, size = empty(n), 0
    for i in range(m):
        size = nb_slide(ordered, size, x[i - n] if i >= n else nan, x[i])
        if size == n:
            for k in range(quantiles.size):
                result[k, i] = nb_ordered(ordered, quantiles[k])
    return result


@njit(cache=True)
def nb_rolling_products(x, y, n):
    """Sum of the products of the differences from the average of each window:
    ```n``` times the covariance. See ```nb_rolling_linreg()```, whatever the
    length is there are two additions per bar and nothing is subtracted."""
    m = x.size
    result = full(m, nan)
    if not 1 <= n <= m:
        return result
    right = empty((n, 3))
    for b in range(0, m, n):
        base_x = x[b] if isfinite(x[b]) else 0.0
        base_y = y[b] if isfinite(y[b]) else 0.0
        sx = sy = s = 0.0
        for k in range(min(n, m - b)):
            u, v = x[b + k] - base_x, y[b + k] - base_y
            sx += u
            sy += v
            s += u * v
            right[k, 0], right[k, 1], right[k, 2] = sx, sy, s
        sx = sy = s = 0.0
        for k in range(min(n, b + 1)):
            if k > 0:
                u, v = x[b - k] - base_x, y[b - k] - base_y
                sx += u
                sy += v
                s += u * v
            end = b - k + n - 1
            if end < m:
                r = n - 1 - k
                result[end] = s + right[r, 2] \
                    - (sx + right[r, 0]) * (sy + right[r, 1]) / n
    return result


@njit(cache=True)
def nb_rolling_sum(x, n):
    """Sum of each window of values that are not negative. It is only zero if
    all of them are."""
    m = x.size
    result = full(m, nan)
    if not 1 <= n <= m:
        return result
    right = empty(n)
    for b in range(0, m, n):
        s = 0.0
        for k in range(min(n, m - b)):
            s += x[b + k]
            right[k] = s
        s = 0.0
        for k in range(min(n, b + 1)):
            if k > 0:
                s += x[b - k]
            end = b - k + n - 1
            if end < m:
                result[end] = s + right[n - 1 - k]
    return result


@njit(cache=True)
def nb_rolling_sums(x, n, min_periods):
    """Sum of the values of each window that are not missing, if there are at
    least ```min_periods``` of them. See ```nb_rolling_linreg()```, nothing is
    subtracted."""
    m = x.size
    result = full(m, nan)
    if n < 1:
        return result
    right, counts = empty(min(n, m)), empty(min(n, m), dtype=int64)
    for b in range(0, m, n):
        s, count = 0.0, 0
        for k in range(min(n, m - b)):
            if not isnan(x[b + k]):
                s += x[b + k]
                count += 1
            right[k], counts[k] = s, count
        s, count = 0.0, 0
        for k in range(max(n - m, 0), n):
            if 0 < k <= b and not isnan(x[b - k]):
                s += x[b - k]
                count += 1
            r = n - 1 - k
            if b + r < m and count + counts[r] >= max(min_periods, 1):
                result[b + r] = s + right[r]
    return result


@njit(cache=True)
def nb_rolling_moments(x, n, min_periods):
    """The number of values of each window that are not missing, their average,
    and the sums of the second, third and fourth power of the differences from
    it, if there are at least ```min_periods``` values. The differences of
    equal values are exactly zero. See ```nb_rolling_linreg()```."""
    m = x.size
    result = full((5, m), nan)
    if n < 1:
        return result
    right = empty((min(n, m), 5))
    equal, last = 0, nan  # How many of the last values are the same
    same = empty(m, dtype=int64)
    for i in range(m):
        if not isnan(x[i]):
            equal = equal + 1 if x[i] == last else 1
            last = x[i]
        same[i] = equal
    for b in range(0, m, n):
        # Relative to a value near the window, for the precision
        base = 0.0
        for k in range(min(n, m)):
            if b + k < m and isfinite(x[b + k]):
                base = x[b + k]
                break
            if k <= b and isfinite(x[b - k]):
                base = x[b - k]
                break
        s1 = s2 = s3 = s4 = count = 0.0
        for k in range(min(n, m - b)):
            v = x[b + k] - base
            if not isnan(v):
                count += 1
                s1 += v
                s2 += v * v
                s3 += v * v * v
                s4 += v * v * v * v
            right[k, 0], right[k, 1], right[k, 2] = count, s1, s2
            right[k, 3], right[k, 4] = s3, s4
        s1 = s2 = s3 = s4 = count = 0.0
        for k in range(max(n - m, 0), n):
            if 0 < k <= b:
                v = x[b - k] - base
                if not isnan(v):
                    count += 1
                    s1 += v
                    s2 += v * v
                    s3 += v * v * v
                    s4 += v * v * v * v
            r = n - 1 - k
            end = b + r
            if end >= m:
                continue
            c = count + right[r, 0]
            if c < max(min_periods, 1):
                continue
            d = (s1 + right[r, 1]) / c
            a2, a3, a4 = s2 + right[r, 2], s3 + right[r, 3], s4 + right[r, 4]
            result[0, end], result[1, end] = c, base + d
            if same[end] >= c:
                result[2:, end] = 0.0
                continue
            result[2, end] = max(a2 - c * d * d, 0.0)
            result[3, end] = a3 - 3 * d * a2 + 2 * c * d ** 3
            result[4, end] = max(
                a4 - 4 * d * a3 + 6 * d * d * a2 - 3 * c * d ** 4, 0.0
            )
    return result


@njit(cache=True, fastmath={"reassoc", "nsz"})
def nb_dot(x, y):
    """Sum of the products. The order of the sum can change, so the processor
    can calculate several of them at once."""
    result = 0.0
    for i in range(x.size):
        result += x[i] * y[i]
    return result


@njit(cache=True)
def nb_cross_products(columns, n, b, result):
    """The sums of the products of the differences from the averages of the
    window, for each pair of the rows of ```columns```, for all of the windows
    of ```n``` bars with the bar ```b```. ```result[k]``` is the one that ends
    at ```b + k```. See ```nb_rolling_linreg()```."""
    p, m = columns.shape
    sums, right = zeros(p), zeros((n, p))
    base, v, products = empty(p), empty(p), zeros((p, p))
    for i in range(p):
        base[i] = columns[i, b] if isfinite(columns[i, b]) else 0.0
    for k in range(min(n, m - b)):
        for i in range(p):
            v[i] = columns[i, b + k] - base[i]
            sums[i] += v[i]
            right[k, i] = sums[i]
            for j in range(i + 1):
                products[i, j] += v[i] * v[j]
                result[k, i, j] = products[i, j]
    products[:], sums[:] = 0.0, 0.0
    for k in range(min(n, b + 1)):
        if k > 0:
            for i in range(p):
                v[i] = columns[i, b - k] - base[i]
                sums[i] += v[i]
                for j in range(i + 1):
                    products[i, j] += v[i] * v[j]
        r = n - 1 - k
        if b + r >= m:
            continue
        for i in range(p):
            for j in range(i + 1):
                value = result[r, i, j] + products[i, j] \
                    - (sums[i] + right[r, i]) * (sums[j] + right[r, j]) / n
                result[r, i, j] = result[r, j, i] = value


@njit(cache=True)
def nb_window_products(columns, result):
    """The same as ```nb_cross_products()``` for a single window"""
    p, n = columns.shape
    centered = empty((p, n))
    for i in range(p):
        centered[i] = columns[i] - columns[i].mean()
        for j in range(i + 1):
            result[i, j] = result[j, i] = nb_dot(centered[i], centered[j])


@njit(cache=True)
def nb_eliminate(a, size, first, last):
    """Removes what follows from the rows ```first``` to ```last - 1``` with a
    least squares fit from the others. False if they are not independent."""
    n = a.shape[0]
    for i in range(first, last):
        if not a[i, i] > 1e-10 * size[i]:
            return False
        for k in range(i + 1, n):
            factor = a[k, i] / a[i, i]
            for j in range(i, n):
                a[k, j] -= factor * a[i, j]
    return True
