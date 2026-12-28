# -*- coding: utf-8 -*-
"""Chart patterns, trend lines, price levels and corrections."""
from numba import njit
from numpy import empty, float64, full, inf, isnan, nan, select, sort, where
from numpy import fmax, fmin
from pandas import DataFrame, Series

from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import v_lowerbound, v_pos_default, v_scalar
from pandas_ta.utils._arrays import divide, sma, total, v_arrays
from pandas_ta.utils._pivots import on_valid, swing_points
from pandas_ta.utils._result import finish

__all__ = [
    "chart_vcp", "correction", "level_touches", "sr_levels", "trendlines"
]


def chart_vcp(
    high: Series, low: Series, threshold: IntFloat = None,
    ratio: IntFloat = None, tolerance: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Volatility Contraction Pattern

    Three falls from highs near each other, each one smaller than the one
    before, while the lows rise. 100 on the bar where the last low is known,
    -100 for the mirror image, else 0.

    Sources:
        * Mark Minervini, "Trade Like a Stock Market Wizard", 2013

    See Also:
        ```chart_triangle```

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        threshold (float): Smallest swing in percent, below 100.
            Default: ```3.0```
        ratio (float): Largest size of a swing as part of the one before, at
            most 1. Default: ```0.8```
        tolerance (float): Largest distance of the three highs (or lows) in
            percent. Default: ```5.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    arrays = v_arrays(10, high, low)
    if arrays is None:
        return
    threshold = float(v_pos_default(threshold, 3.0))
    threshold = threshold if threshold < 100 else 3.0
    ratio = float(v_pos_default(ratio, 0.8))
    ratio = ratio if ratio <= 1 else 0.8
    tolerance = float(v_lowerbound(tolerance, 0, 5.0, strict=False))

    # Calculate
    prices, _, kinds, known = swing_points(*arrays, threshold, 6)
    p0, p1, p2, p3, p4, p5 = prices

    # The sign makes a fall and its mirror image, a rise, positive.
    sign = -kinds
    first = divide(sign * (p5 - p4), p5)
    second = divide(sign * (p3 - p2), p3)
    third = divide(sign * (p1 - p0), p1)
    largest = fmax(fmax(p1, p3), p5)
    smallest = fmin(fmin(p1, p3), p5)

    found = (
        (known == 1)
        & (second <= ratio * first) & (third <= ratio * second)
        & (100 * (largest - smallest) <= tolerance * smallest)
        & (sign * p4 < sign * p2) & (sign * p2 < sign * p0)
    )
    result = where(found, 100 * sign, 0.0)
    result[isnan(arrays[0]) | isnan(arrays[1])] = nan

    # Offset, Fill, Name and Category
    return finish(
        result, f"VCP_{threshold}", "pattern", high.index, offset, kwargs
    )


def trendlines(
    high: Series, low: Series, close: Series, left: Int = None,
    right: Int = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Trend Lines

    The straight lines through the last two pivot lows (support) and the last
    two pivot highs (resistance), continued until the bar. A close that
    crosses the resistance upward or the support downward is a break.

    See Also:
        ```fractal```, ```pivots```

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        left (int): Bars before a pivot. Default: ```5```
        right (int): Bars after a pivot, until it is known. Default: ```5```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns: support, resistance, break (100 upward,
            -100 downward, else 0)
    """
    # Validate
    left = int(v_lowerbound(left, 1, 5, strict=False))
    right = int(v_lowerbound(right, 1, 5, strict=False))
    arrays = v_arrays(left + right + 1, high, low, close)
    if arrays is None:
        return

    # Calculate
    support, resistance, breaks = on_valid(
        nb_trendlines, *arrays, args=(left, right)
    )

    # Offset, Fill, Name and Category
    _props = f"_{left}_{right}"
    data = {
        f"TLINEs{_props}": support,
        f"TLINEr{_props}": resistance,
        f"TLINEb{_props}": breaks,
    }
    return finish(
        data, f"TLINE{_props}", "pattern", high.index, offset, kwargs
    )


@njit(cache=True)
def nb_is_pivot(x, i, left, right, sign):
    """If bar i is a pivot high (sign 1) or a pivot low (sign -1)."""
    if i < left or i + right >= x.size:
        return False
    for j in range(i - left, i + right + 1):
        if j != i and sign * x[j] >= sign * x[i]:
            return False
    return True


@njit(cache=True)
def nb_trendlines(high, low, close, left, right):
    size = close.size
    support, resistance = full(size, nan), full(size, nan)
    breaks = full(size, 0.0)
    # Bar and price of the last pivot and of the one before
    low_bar = low_bar1 = high_bar = high_bar1 = -1
    low_price = low_price1 = high_price = high_price1 = nan

    for t in range(size):
        i = t - right
        if nb_is_pivot(low, i, left, right, -1.0):
            low_bar1, low_price1 = low_bar, low_price
            low_bar, low_price = i, low[i]
        if nb_is_pivot(high, i, left, right, 1.0):
            high_bar1, high_price1 = high_bar, high_price
            high_bar, high_price = i, high[i]

        if low_bar1 >= 0:
            slope = (low_price - low_price1) / (low_bar - low_bar1)
            support[t] = low_price + slope * (t - low_bar)
        if high_bar1 >= 0:
            slope = (high_price - high_price1) / (high_bar - high_bar1)
            resistance[t] = high_price + slope * (t - high_bar)

        if t > 0:
            if (close[t] > resistance[t]
                    and close[t - 1] <= resistance[t - 1]):
                breaks[t] = 100.0
            elif close[t] < support[t] and close[t - 1] >= support[t - 1]:
                breaks[t] = -100.0

    return support, resistance, breaks


def sr_levels(
    high: Series, low: Series, close: Series, left: Int = None,
    right: Int = None, count: Int = None, tolerance: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Support and Resistance Levels

    The last pivots are put in groups of similar prices. The mean of a group
    is a level, and the number of its pivots the strength. Shown are the next
    level below the close and the next one above it.

    See Also:
        ```vwsr```

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        left (int): Bars before a pivot. Default: ```5```
        right (int): Bars after a pivot, until it is known. Default: ```5```
        count (int): Number of the last pivots that are used.
            Default: ```20```
        tolerance (float): Largest distance in percent from the lowest price
            of a group. Default: ```1.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 4 columns: support, its strength, resistance, its
            strength
    """
    # Validate
    left = int(v_lowerbound(left, 1, 5, strict=False))
    right = int(v_lowerbound(right, 1, 5, strict=False))
    count = int(v_lowerbound(count, 1, 20, strict=False))
    tolerance = float(v_lowerbound(tolerance, 0, 1.0, strict=False))
    arrays = v_arrays(left + right + 1, high, low, close)
    if arrays is None:
        return

    # Calculate
    support, support_n, resistance, resistance_n = on_valid(
        nb_sr_levels, *arrays, args=(left, right, count, tolerance)
    )

    # Offset, Fill, Name and Category
    _props = f"_{left}_{right}_{count}"
    data = {
        f"SUP{_props}": support,
        f"SUPn{_props}": support_n,
        f"RES{_props}": resistance,
        f"RESn{_props}": resistance_n,
    }
    return finish(data, f"SR{_props}", "pattern", high.index, offset, kwargs)


@njit(cache=True)
def nb_sr_levels(high, low, close, left, right, count, tolerance):
    size = close.size
    support, support_n = full(size, nan), full(size, nan)
    resistance, resistance_n = full(size, nan), full(size, nan)

    # There are never more than two pivots per bar.
    count = min(count, 2 * size + 1)
    pivots = empty(count, float64)
    levels, strengths = empty(count, float64), empty(count, float64)
    found = groups = 0

    for t in range(size):
        i = t - right
        before = found
        if nb_is_pivot(high, i, left, right, 1.0):
            pivots[found % count] = high[i]
            found += 1
        if nb_is_pivot(low, i, left, right, -1.0):
            pivots[found % count] = low[i]
            found += 1

        if found > before:
            prices = sort(pivots[:min(found, count)])
            groups = 0
            first, excess, members = prices[0], 0.0, 0
            for price in prices:
                if 100 * (price - first) > tolerance * abs(first):
                    levels[groups] = first + excess / members
                    strengths[groups] = members
                    groups += 1
                    first, excess, members = price, 0.0, 0
                excess += price - first
                members += 1
            levels[groups] = first + excess / members
            strengths[groups] = members
            groups += 1

        # The levels are in rising order.
        for g in range(groups):
            if levels[g] > close[t]:
                resistance[t], resistance_n[t] = levels[g], strengths[g]
                break
            support[t], support_n[t] = levels[g], strengths[g]

    return support, support_n, resistance, resistance_n


def level_touches(
    open_: Series, high: Series, low: Series, close: Series,
    level: Series | IntFloat = None, length: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Touches and Bounces of a Level

    Shows if a bar touches a level, how often that happened lately, and if
    the bar bounced: it touched the level, but opened and closed on the same
    side of it.

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        level (pd.Series | float): The level, one for each bar or one number.
            Default: the simple moving average of 50 closes
        length (int): The period of the number of touches. Default: ```20```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns: touch (1 or 0), number of touches, bounce
            (100 from above, -100 from below, else 0)
    """
    # Validate
    length = int(v_lowerbound(length, 1, 20, strict=False))
    is_series = isinstance(level, Series)
    number = nan if is_series else v_scalar(level, nan)
    use_average = not is_series and not abs(number) < inf
    minimum = max(length, 50) if use_average else length
    arrays = v_arrays(minimum, open_, high, low, close)
    if arrays is None:
        return
    open_a, high_a, low_a, close_a = arrays

    if is_series:
        levels = v_arrays(minimum, open_, level)
        if levels is None:
            return
        line = levels[1]
    elif use_average:
        line = sma(close_a, 50)
    else:
        line = full(close_a.size, number)

    # Calculate
    missing = isnan(open_a + high_a + low_a + close_a + line)
    touch = where((low_a <= line) & (line <= high_a), 1.0, 0.0)
    above = (low_a <= line) & (open_a > line) & (close_a > line)
    below = (high_a >= line) & (open_a < line) & (close_a < line)
    bounce = select([above, below], [100.0, -100.0], 0.0)
    touch[missing] = nan
    bounce[missing] = nan

    # Offset, Fill, Name and Category
    data = {
        f"TOUCH_{length}": touch,
        f"TOUCHn_{length}": total(touch, length),
        f"BOUNCE_{length}": bounce,
    }
    return finish(
        data, f"TOUCH_{length}", "pattern", open_.index, offset, kwargs
    )


def correction(
    high: Series, low: Series, close: Series, threshold: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Last Major Correction

    The depth of the last fall from a highest high that was at least as large
    as the threshold, and the gain since its lowest low. The correction is
    over when a high is above the old peak; its depth stays until the next.

    See Also:
        ```drawdown```

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        threshold (float): Smallest correction in percent, below 100.
            Default: ```10.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: depth in percent (negative), gain since the
            lowest low in percent
    """
    # Validate
    arrays = v_arrays(2, high, low, close)
    if arrays is None:
        return
    threshold = float(v_pos_default(threshold, 10.0))
    threshold = threshold if threshold < 100 else 10.0

    # Calculate
    depth, gain = on_valid(nb_correction, *arrays, args=(threshold,))

    # Offset, Fill, Name and Category
    data = {f"CORR_{threshold}": depth, f"CORRg_{threshold}": gain}
    return finish(
        data, f"CORR_{threshold}", "pattern", high.index, offset, kwargs
    )


@njit(cache=True)
def nb_correction(high, low, close, threshold):
    size = close.size
    depth, gain = full(size, nan), full(size, nan)
    peak, lowest, last_depth = -inf, nan, nan
    active = False

    for t in range(size):
        if high[t] > peak:
            peak = high[t]
            active = False

        if active:
            begins = low[t] < lowest
        else:
            begins = peak > 0 and 100 * (peak - low[t]) >= threshold * peak
        if begins:
            active = True
            lowest = low[t]
            last_depth = 100 * lowest / peak - 100

        depth[t] = last_depth
        if lowest != 0:
            gain[t] = 100 * close[t] / lowest - 100

    return depth, gain
