# -*- coding: utf-8 -*-
# Adapted from Wickra (MIT License), rewritten in Python with changes. See
# THIRD_PARTY_LICENSES.
"""Fibonacci levels from the R community"""
from numba import njit
from numpy import (
    arange,
    array,
    full,
    isnan,
    maximum,
    minimum,
    nan,
    searchsorted,
    sqrt,
    where,
    zeros
)
from pandas import DataFrame, Series
from pandas_ta._typing import Array, DictLike, Int, IntFloat
from pandas_ta.utils import v_pos_default
from pandas_ta.utils._arrays import v_arrays
from pandas_ta.utils._pivots import swing_points
from pandas_ta.utils._result import finish

__all__ = [
    "fib_arcs",
    "fib_auto",
    "fib_channel",
    "fib_confluence",
    "fib_extension",
    "fib_fan",
    "fib_projection",
    "fib_retracement",
    "fib_zones",
    "golden_pocket",
]


def fib_retracement(
    high: Series, low: Series, threshold: IntFloat = None, offset: Int = None,
    **kwargs: DictLike
) -> DataFrame:
    """Fibonacci Retracement

    The levels between the end and the start of the last move between two
    swings, where a correction often ends.

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        threshold (float): Percent that the price moves back after a swing.
            Default: ```5.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 7 columns: the levels at 0, 0.236, 0.382, 0.5, 0.618,
            0.786 and 1

    Note:
        A swing is only known after the price moved ```threshold``` percent
        away from it, and it is only used from then on. So the results are
        suitable for backtesting.
    """
    # Validate
    threshold = v_pos_default(threshold, 5.0)
    data = v_arrays(2, high, low)
    if data is None:
        return

    # Calculate
    h, l = data
    p, bars, _, _ = swing_points(h, l, threshold, 2)
    end, start = p
    leg = start - end

    # Offset, Fill, Name and Category
    data = {
        f"FIB0_{threshold}": end + 0 * leg,
        f"FIB236_{threshold}": end + 0.236 * leg,
        f"FIB382_{threshold}": end + 0.382 * leg,
        f"FIB500_{threshold}": end + 0.5 * leg,
        f"FIB618_{threshold}": end + 0.618 * leg,
        f"FIB786_{threshold}": end + 0.786 * leg,
        f"FIB1000_{threshold}": start
    }
    return finish(data, f"FIB_{threshold}", "pattern", high.index, offset, kwargs)


def fib_auto(
    high: Series, low: Series, threshold: IntFloat = None, offset: Int = None,
    **kwargs: DictLike
) -> DataFrame:
    """Auto Fibonacci

    The Fibonacci retracement of the largest of the last five moves between
    swings, instead of the last one.

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        threshold (float): Percent that the price moves back after a swing.
            Default: ```5.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 7 columns: the levels at 0, 0.236, 0.382, 0.5, 0.618,
            0.786 and 1

    Note:
        A swing is only known after the price moved ```threshold``` percent
        away from it, and it is only used from then on. So the results are
        suitable for backtesting.
    """
    # Validate
    threshold = v_pos_default(threshold, 5.0)
    data = v_arrays(2, high, low)
    if data is None:
        return

    # Calculate
    h, l = data
    p, bars, _, _ = swing_points(h, l, threshold, 6)
    size = abs(p[1:] - p[:-1])
    size = where(isnan(size), -1, size)
    k = size.argmax(axis=0)
    column = arange(k.size)
    end, start = p[k, column], p[k + 1, column]
    leg = start - end

    # Offset, Fill, Name and Category
    data = {
        f"AFIB0_{threshold}": end + 0 * leg,
        f"AFIB236_{threshold}": end + 0.236 * leg,
        f"AFIB382_{threshold}": end + 0.382 * leg,
        f"AFIB500_{threshold}": end + 0.5 * leg,
        f"AFIB618_{threshold}": end + 0.618 * leg,
        f"AFIB786_{threshold}": end + 0.786 * leg,
        f"AFIB1000_{threshold}": start
    }
    return finish(data, f"AFIB_{threshold}", "pattern", high.index, offset, kwargs)


def fib_extension(
    high: Series, low: Series, threshold: IntFloat = None, offset: Int = None,
    **kwargs: DictLike
) -> DataFrame:
    """Fibonacci Extension

    The levels beyond the end of the last move between two swings, measured
    from its start: targets if the move continues.

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        threshold (float): Percent that the price moves back after a swing.
            Default: ```5.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 5 columns: the levels at 1.272, 1.414, 1.618, 2 and
            2.618

    Note:
        A swing is only known after the price moved ```threshold``` percent
        away from it, and it is only used from then on. So the results are
        suitable for backtesting.
    """
    # Validate
    threshold = v_pos_default(threshold, 5.0)
    data = v_arrays(2, high, low)
    if data is None:
        return

    # Calculate
    h, l = data
    p, bars, _, _ = swing_points(h, l, threshold, 2)
    end, start = p
    leg = end - start

    # Offset, Fill, Name and Category
    data = {
        f"FIBE1272_{threshold}": start + 1.272 * leg,
        f"FIBE1414_{threshold}": start + 1.414 * leg,
        f"FIBE1618_{threshold}": start + 1.618 * leg,
        f"FIBE2000_{threshold}": start + 2 * leg,
        f"FIBE2618_{threshold}": start + 2.618 * leg
    }
    return finish(data, f"FIBE_{threshold}", "pattern", high.index, offset, kwargs)


def fib_projection(
    high: Series, low: Series, threshold: IntFloat = None, offset: Int = None,
    **kwargs: DictLike
) -> DataFrame:
    """Fibonacci Projection

    The length of the first of the last two moves between swings, added to the
    last swing: targets for the next move.

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        threshold (float): Percent that the price moves back after a swing.
            Default: ```5.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 4 columns: the levels at 0.618, 1, 1.618 and 2.618

    Note:
        A swing is only known after the price moved ```threshold``` percent
        away from it, and it is only used from then on. So the results are
        suitable for backtesting.
    """
    # Validate
    threshold = v_pos_default(threshold, 5.0)
    data = v_arrays(2, high, low)
    if data is None:
        return

    # Calculate
    h, l = data
    p, bars, _, _ = swing_points(h, l, threshold, 3)
    last, leg = p[0], p[1] - p[2]

    # Offset, Fill, Name and Category
    data = {
        f"FIBP618_{threshold}": last + 0.618 * leg,
        f"FIBP1000_{threshold}": last + leg,
        f"FIBP1618_{threshold}": last + 1.618 * leg,
        f"FIBP2618_{threshold}": last + 2.618 * leg
    }
    return finish(data, f"FIBP_{threshold}", "pattern", high.index, offset, kwargs)


def fib_channel(
    high: Series, low: Series, threshold: IntFloat = None, offset: Int = None,
    **kwargs: DictLike
) -> DataFrame:
    """Fibonacci Channel

    A line through the first and the last of three swings, and parallel lines
    at parts of the distance to the swing between them.

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        threshold (float): Percent that the price moves back after a swing.
            Default: ```5.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 4 columns: the line, and the lines at 0.618, 1 and
            1.618

    Note:
        A swing is only known after the price moved ```threshold``` percent
        away from it, and it is only used from then on. So the results are
        suitable for backtesting.
    """
    # Validate
    threshold = v_pos_default(threshold, 5.0)
    data = v_arrays(2, high, low)
    if data is None:
        return

    # Calculate
    h, l = data
    p, bars, _, _ = swing_points(h, l, threshold, 3)
    slope = (p[0] - p[2]) / (bars[0] - bars[2])
    width = p[1] - p[2] - slope * (bars[1] - bars[2])
    base = p[2] + slope * (arange(h.size) - bars[2])

    # Offset, Fill, Name and Category
    data = {
        f"FIBCb_{threshold}": base,
        f"FIBC618_{threshold}": base + 0.618 * width,
        f"FIBC1000_{threshold}": base + width,
        f"FIBC1618_{threshold}": base + 1.618 * width
    }
    return finish(data, f"FIBC_{threshold}", "pattern", high.index, offset, kwargs)


def fib_fan(
    high: Series, low: Series, threshold: IntFloat = None, offset: Int = None,
    **kwargs: DictLike
) -> DataFrame:
    """Fibonacci Fan

    Lines from the start of the last move between two swings through the
    Fibonacci retracements at its end.

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        threshold (float): Percent that the price moves back after a swing.
            Default: ```5.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns: the lines at 0.382, 0.5 and 0.618

    Note:
        A swing is only known after the price moved ```threshold``` percent
        away from it, and it is only used from then on. So the results are
        suitable for backtesting.
    """
    # Validate
    threshold = v_pos_default(threshold, 5.0)
    data = v_arrays(2, high, low)
    if data is None:
        return

    # Calculate
    h, l = data
    p, bars, _, _ = swing_points(h, l, threshold, 2)
    end, start = p
    line = (end - start) * (arange(h.size) - bars[1]) / (bars[0] - bars[1])

    # Offset, Fill, Name and Category
    data = {
        f"FIBF382_{threshold}": start + (1 - 0.382) * line,
        f"FIBF500_{threshold}": start + (1 - 0.5) * line,
        f"FIBF618_{threshold}": start + (1 - 0.618) * line
    }
    return finish(data, f"FIBF_{threshold}", "pattern", high.index, offset, kwargs)


def fib_arcs(
    high: Series, low: Series, threshold: IntFloat = None, offset: Int = None,
    **kwargs: DictLike
) -> DataFrame:
    """Fibonacci Arcs

    Arcs around the end of the last move between two swings: they start at the
    Fibonacci retracements and are at the end again after as many bars as the
    move had.

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        threshold (float): Percent that the price moves back after a swing.
            Default: ```5.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns: the arcs at 0.382, 0.5 and 0.618

    Note:
        A swing is only known after the price moved ```threshold``` percent
        away from it, and it is only used from then on. So the results are
        suitable for backtesting.
    """
    # Validate
    threshold = v_pos_default(threshold, 5.0)
    data = v_arrays(2, high, low)
    if data is None:
        return

    # Calculate
    h, l = data
    p, bars, _, _ = swing_points(h, l, threshold, 2)
    end, start = p
    part = (arange(h.size) - bars[0]) / (bars[0] - bars[1])
    height = (start - end) * sqrt(maximum(1 - part ** 2, 0))

    # Offset, Fill, Name and Category
    data = {
        f"FIBA382_{threshold}": end + 0.382 * height,
        f"FIBA500_{threshold}": end + 0.5 * height,
        f"FIBA618_{threshold}": end + 0.618 * height
    }
    return finish(data, f"FIBA_{threshold}", "pattern", high.index, offset, kwargs)


def golden_pocket(
    high: Series, low: Series, threshold: IntFloat = None, offset: Int = None,
    **kwargs: DictLike
) -> DataFrame:
    """Golden Pocket

    The zone between the retracements at 0.618 and 0.65 of the last move
    between two swings.

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        threshold (float): Percent that the price moves back after a swing.
            Default: ```5.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns: lower end, middle and upper end

    Note:
        A swing is only known after the price moved ```threshold``` percent
        away from it, and it is only used from then on. So the results are
        suitable for backtesting.
    """
    # Validate
    threshold = v_pos_default(threshold, 5.0)
    data = v_arrays(2, high, low)
    if data is None:
        return

    # Calculate
    h, l = data
    p, bars, _, _ = swing_points(h, l, threshold, 2)
    end, start = p
    a, b = end + 0.618 * (start - end), end + 0.65 * (start - end)

    # Offset, Fill, Name and Category
    data = {
        f"GPl_{threshold}": minimum(a, b),
        f"GPm_{threshold}": (a + b) / 2,
        f"GPu_{threshold}": maximum(a, b)
    }
    return finish(data, f"GP_{threshold}", "pattern", high.index, offset, kwargs)


def fib_zones(
    high: Series, low: Series, threshold: IntFloat = None, offset: Int = None,
    **kwargs: DictLike
) -> DataFrame:
    """Fibonacci Time Zones

    The bars at a Fibonacci number of bars after the last swing: 1, 2, 3, 5, 8,
    13, ...

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        threshold (float): Percent that the price moves back after a swing.
            Default: ```5.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: 1 on these bars and otherwise 0, and the
            bars until the next one

    Note:
        A swing is only known after the price moved ```threshold``` percent
        away from it, and it is only used from then on. So the results are
        suitable for backtesting.
    """
    # Validate
    threshold = v_pos_default(threshold, 5.0)
    data = v_arrays(2, high, low)
    if data is None:
        return

    # Calculate
    h, l = data
    p, bars, _, _ = swing_points(h, l, threshold, 1)
    distance = arange(h.size) - bars[0]
    zones = _fibonacci(h.size)
    k = searchsorted(zones, where(isnan(distance), 0, distance))
    is_zone = 1.0 * (zones[k] == distance)
    after = zones[where(is_zone == 1, k + 1, k)]

    # Offset, Fill, Name and Category
    data = {
        f"FIBZ_{threshold}": where(isnan(distance), nan, is_zone),
        f"FIBZn_{threshold}": after - distance
    }
    return finish(data, f"FIBZ_{threshold}", "pattern", high.index, offset, kwargs)


def _fibonacci(size: Int) -> Array:
    """The numbers 1, 2, 3, 5, ... with two of them above ```size```"""
    result = [1.0, 2.0]
    while result[-2] <= size:
        result.append(result[-1] + result[-2])
    return array(result)


def fib_confluence(
    high: Series, low: Series, threshold: IntFloat = None, offset: Int = None,
    **kwargs: DictLike
) -> DataFrame:
    """Fibonacci Confluence

    The price near which are the most of the 0.382, 0.5 and 0.618 retracements
    of the last five moves between swings.

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        threshold (float): Percent that the price moves back after a swing.
            Default: ```5.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: the average of the levels that are at most
            3% away, and their number

    Note:
        A swing is only known after the price moved ```threshold``` percent
        away from it, and it is only used from then on. So the results are
        suitable for backtesting.
    """
    # Validate
    threshold = v_pos_default(threshold, 5.0)
    data = v_arrays(2, high, low)
    if data is None:
        return

    # Calculate
    h, l = data
    p, bars, _, _ = swing_points(h, l, threshold, 6)
    price, count = nb_confluence(p, 0.03)

    # Offset, Fill, Name and Category
    data = {
        f"FIBCONF_{threshold}": price,
        f"FIBCONFn_{threshold}": count
    }
    return finish(
        data, f"FIBCONF_{threshold}", "pattern", high.index, offset, kwargs
    )


@njit(cache=True)
def nb_confluence(p, part):
    m = p.shape[1]
    prices, counts = full(m, nan), full(m, nan)
    levels = zeros(3 * p.shape[0])
    for i in range(m):
        if isnan(p[2, i]):
            continue
        size = 0
        for k in range(p.shape[0] - 1, 0, -1):  # The oldest move first
            if not isnan(p[k, i]):
                for ratio in (0.382, 0.5, 0.618):
                    levels[size] = p[k - 1, i] + ratio * (p[k, i] - p[k - 1, i])
                    size += 1
        most = 0
        for center in levels[:size]:
            count, value = 0, 0.0
            for x in levels[:size]:
                if abs(x - center) <= part * max(abs(x), abs(center)):
                    count += 1
                    value += x
            if count >= most:
                most, prices[i], counts[i] = count, value / count, count
    return prices, counts
