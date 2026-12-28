# -*- coding: utf-8 -*-
# Adapted from Wickra (MIT License), rewritten in Python with changes. See
# THIRD_PARTY_LICENSES.
"""Volume at price from the R community"""
from numba import njit
from numpy import (
    arange,
    ceil,
    concatenate,
    floor,
    full,
    inf,
    int64,
    isnan,
    nan,
    searchsorted,
    unique,
    where,
    zeros
)
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import (
    v_anchor,
    v_datetime_ordered,
    v_lowerbound,
    v_pos_default
)
from pandas_ta.utils._arrays import groups, v_arrays
from pandas_ta.utils._pivots import on_valid
from pandas_ta.utils._result import finish

__all__ = [
    "naked_poc",
    "value_area",
]


def naked_poc(
    high: Series, low: Series, close: Series, volume: Series,
    length: Int = None, bins: Int = None, anchor: str = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Naked Point of Control

    The price with the most volume of each session attracts later prices. This
    is the nearest one of all complete sessions that has not been reached
    again.

    Sources:
        * J. Peter Steidlmayer and Steven B. Hawkins, "Steidlmayer on
          Markets", 2003

    See Also:
        ```value_area``` and ```vp```

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        volume (pd.Series): ```volume``` Series
        length (int): Number of bars of each session. Default: ```20```
        bins (int): Number of parts of the range of a session. Default:
            ```24```
        anchor (str): If it is not empty, like ```"D"``` or ```"W"```, the
            sessions follow the dates instead of ```length```. Default:
            ```""```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is empty if there is none
    """
    # Validate
    length = v_pos_default(length, 20)
    bins = v_lowerbound(bins, 1, 24)
    anchor = v_anchor(anchor, "")
    data = v_arrays(length, high, low, close, volume)
    if data is None:
        return

    # Calculate
    h, l, c, v = data
    if anchor:
        if not v_datetime_ordered(close):
            return
        group = groups(close.index, anchor)
        missing = isnan(h + l + c + v)
        result = full(c.size, nan)
        result[~missing] = nb_naked_poc(
            *[x[~missing] for x in data], group[~missing], bins, 0
        )
        _props = f"_{anchor}_{bins}"
    else:
        result = on_valid(nb_naked_poc, *data, v, args=(bins, length))
        _props = f"_{length}_{bins}"

    # Offset, Fill, Name and Category
    return finish(result, f"NPOC{_props}", "volume", high.index, offset, kwargs)


@njit(cache=True)
def nb_histogram(high, low, volume, bins):
    """Volume at each price, number of bars there, lowest price, and size of
    the bins. The volume of a bar is spread over all prices of its range.

    Group ```k``` has the bins from ```edges[k]``` until before
    ```edges[k + 1]```, and each of them has the volume ```counts[k]```. If
    there are many bins, most of them have the same volume as their neighbors:
    ```n``` bars have at most ```2 * n``` groups. So the work depends on the
    number of bars, and not on the number of bins.
    """
    n = high.size
    lowest = low.min()
    width = (high.max() - lowest) / bins
    first, last = zeros(n), zeros(n)
    if width > 0:
        for i in range(n):
            first[i] = min(floor((low[i] - lowest) / width), bins - 1.0)
            last[i] = min(floor((high[i] - lowest) / width), bins - 1.0)
    if bins <= 2 * n * n:  # Less than ```n``` bars times ```2 * n``` groups
        edges = arange(0.0, bins + 1.0)
        begin, end = first.astype(int64), last.astype(int64) + 1
    else:
        edges = unique(concatenate((first, last + 1)))
        begin = searchsorted(edges, first)
        end = searchsorted(edges, last + 1)
    counts, bars = zeros(edges.size - 1), zeros(edges.size - 1)
    for i in range(n):
        for k in range(begin[i], end[i]):
            counts[k] += volume[i] / (last[i] - first[i] + 1)
            bars[k] += 1
    return edges, counts, bars, lowest, width


@njit(cache=True)
def nb_naked_poc(high, low, close, volume, group, bins, fixed):
    """Sessions with ```fixed``` bars are complete with the last one. If it is
    zero, they are complete when the next bar has another ```group```."""
    m = close.size
    result = full(m, nan)
    prices = zeros(m)
    count, start = 0, 0
    for i in range(m):
        if not fixed and i > 0 and group[i] != group[i - 1]:
            edges, counts, _, lowest, width = nb_histogram(
                high[start:i], low[start:i], volume[start:i], bins
            )
            prices[count] = lowest + (edges[counts.argmax()] + 0.5) * width
            count, start = count + 1, i
        kept = 0
        for k in range(count):
            if not low[i] <= prices[k] <= high[i]:
                prices[kept] = prices[k]
                kept += 1
        count = kept
        if fixed and i + 1 - start == fixed:
            edges, counts, _, lowest, width = nb_histogram(
                high[start:i + 1], low[start:i + 1], volume[start:i + 1], bins
            )
            prices[count] = lowest + (edges[counts.argmax()] + 0.5) * width
            count, start = count + 1, i + 1
        best = inf
        for k in range(count):
            if abs(prices[k] - close[i]) < best:
                best, result[i] = abs(prices[k] - close[i]), prices[k]
    return result


def value_area(
    high: Series, low: Series, volume: Series, length: Int = None,
    bins: Int = None, percent: IntFloat = None, offset: Int = None,
    **kwargs: DictLike
) -> DataFrame:
    """Rolling Volume Profile

    At which prices the volume of the last bars was traded. The value area is
    the range around the price with the most volume, the Point of Control, that
    has the given part of it.

    Sources:
        * J. Peter Steidlmayer and Steven B. Hawkins, "Steidlmayer on
          Markets", 2003

    See Also:
        ```vp``` for the volume at all prices

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        volume (pd.Series): ```volume``` Series
        length (int): The period. Default: ```20```
        bins (int): Number of parts of the range of the period. Default:
            ```50```
        percent (float): Percentage of the volume in the value area, up to 100.
            Default: ```70.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 6 columns: Value Area Low, Point of Control, Value Area
            High, price with the least volume that was traded, shape (1 if the
            Point of Control is in the upper third of the range, -1 in the
            lower third, or 0), and number of parts of the range where only a
            single bar traded
    """
    # Validate
    length = v_lowerbound(length, 1, 20)
    bins = v_lowerbound(bins, 2, 50)
    percent = v_pos_default(percent, 70.0)
    data = v_arrays(length, high, low, volume)
    if data is None:
        return

    # Calculate
    h, l, v = data
    result = nb_value_area(h, l, v, length, bins, min(percent, 100.0) / 100)
    _props = f"_{length}_{bins}_{percent}"

    # Offset, Fill, Name and Category
    data = {
        f"VAL{_props}": result[0],
        f"POC{_props}": result[1],
        f"VAH{_props}": result[2],
        f"LVN{_props}": result[3],
        f"VSHAPE{_props}": result[4],
        f"SPRINT{_props}": result[5]
    }
    return finish(data, f"VA{_props}", "volume", high.index, offset, kwargs)


@njit(cache=True)
def nb_value_area(high, low, volume, n, bins, part):
    result = full((6, high.size), nan)
    for i in range(n - 1, high.size):
        h, l = high[i - n + 1:i + 1], low[i - n + 1:i + 1]
        v = volume[i - n + 1:i + 1]
        if isnan(h.sum() + l.sum() + v.sum()):
            continue
        edges, counts, bars, lowest, width = nb_histogram(h, l, v, bins)
        sizes = edges[1:] - edges[:-1]
        group = counts.argmax()
        poc = edges[group]
        inside, target = counts[group], part * (counts * sizes).sum()
        if not inside > 0:
            continue
        # The groups of the first and of the last bin of the value area
        down = up = group
        first = last = poc
        while inside < target:
            # The groups of the next bins
            lower = down if first > edges[down] else down - 1
            upper = up if last + 1 < edges[up + 1] else up + 1
            below = counts[lower] if lower >= 0 else -inf
            above = counts[upper] if upper < counts.size else -inf
            if above == below == -inf:
                break
            # Until the end of a group, each bin adds the same volume
            if above >= below:
                size, more = edges[upper + 1] - last - 1, above
            else:
                size, more = first - edges[lower], below
            if more > 0:
                size = min(size, max(ceil((target - inside) / more), 1.0))
            inside += size * more
            if above >= below:
                last, up = last + size, upper
            else:
                first, down = first - size, lower
        least = edges[where(counts > 0, counts, inf).argmin()]
        shape = 1.0 * (poc >= bins - bins // 3) - (poc < bins // 3)
        result[0, i] = lowest + width * first
        result[1, i] = lowest + width * (poc + 0.5)
        result[2, i] = lowest + width * (last + 1)
        result[3, i] = lowest + width * (least + 0.5)
        result[4, i] = shape if width > 0 else 0.0
        result[5, i] = sizes[bars == 1].sum() if width > 0 else 0.0
    return result
