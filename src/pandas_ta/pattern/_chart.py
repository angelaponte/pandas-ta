# -*- coding: utf-8 -*-
# Adapted from Wickra (MIT License), rewritten in Python with changes. See
# THIRD_PARTY_LICENSES.
"""Chart patterns from the R community"""
from numpy import isnan, maximum, minimum, nan, where
from pandas import Series
from pandas_ta._typing import Array, DictLike, Int, IntFloat, List
from pandas_ta.utils import v_pos_default, v_scalar
from pandas_ta.utils._arrays import v_arrays
from pandas_ta.utils._pivots import similar, swing_points
from pandas_ta.utils._result import finish

__all__ = [
    "chart_cup_handle",
    "chart_double",
    "chart_flag",
    "chart_head_shoulders",
    "chart_rectangle",
    "chart_triangle",
    "chart_triple",
    "chart_wedge",
]


def _signal(bullish: Array, bearish: Array, swings: List[Array]) -> Array:
    """1 or -1 on the bar where the last swing is known, otherwise 0. It is
    empty until there are enough swings."""
    prices, _, _, known = swings
    result = known * (1.0 * bullish - 1.0 * (bearish & ~bullish))
    return where(isnan(prices[-1]), nan, result)


def _legs(p: Array, kind: Array) -> List[Array]:
    """The last two highs and the last two lows, the last one first"""
    is_high = kind > 0
    return [
        where(is_high, p[0], p[1]), where(is_high, p[2], p[3]),
        where(is_high, p[1], p[0]), where(is_high, p[3], p[2])
    ]


def chart_cup_handle(
    high: Series, low: Series, threshold: IntFloat = None,
    tolerance: IntFloat = None, scalar: IntFloat = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Chart Pattern: Cup and Handle

    Two highs of the same height with a low between them, the cup, and then a
    higher low, the handle. The opposite is a sign of falling prices.

    Sources:
        * William J. O'Neil, "How to Make Money in Stocks", 1988

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        threshold (float): Percent that the price moves back after a swing.
            Default: ```5.0```
        tolerance (float): Difference of prices that are still about the same,
            in percent. Default: ```3.0```
        scalar (float): Value of a sign of rising prices, and with a minus sign
            of falling prices. Default: ```100.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column

    Note:
        The last swing is only known after the price moved ```threshold```
        percent away from it, and the signal is on that bar. So the results
        are suitable for backtesting.
    """
    # Validate
    threshold = v_pos_default(threshold, 5.0)
    tolerance = v_pos_default(tolerance, 3.0)
    scalar = v_scalar(scalar, 100.0)
    data = v_arrays(2, high, low)
    if data is None:
        return

    # Calculate
    h, l = data
    swings = swing_points(h, l, threshold, 4)
    p, _, kind, _ = swings
    left, bottom, right, handle = p[3], p[2], p[1], p[0]
    rims = similar(left, right, tolerance / 100)
    inside = (handle - bottom) * (handle - right) < 0
    bullish = rims & inside & (handle > bottom)
    bearish = rims & inside & (handle < bottom)
    result = _signal(bullish & (kind < 0), bearish & (kind > 0), swings)

    # Offset, Fill, Name and Category
    return finish(
        scalar * result, f"CUP_{threshold}_{tolerance}", "pattern", high.index,
        offset, kwargs
    )


def chart_double(
    high: Series, low: Series, threshold: IntFloat = None,
    tolerance: IntFloat = None, scalar: IntFloat = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Chart Pattern: Double Top and Double Bottom

    Two swing highs, or two swing lows, at about the same price.

    Sources:
        * Robert D. Edwards and John Magee, "Technical Analysis of Stock
          Trends", 1948

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        threshold (float): Percent that the price moves back after a swing.
            Default: ```5.0```
        tolerance (float): Difference of prices that are still about the same,
            in percent. Default: ```3.0```
        scalar (float): Value of a sign of rising prices, and with a minus sign
            of falling prices. Default: ```100.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column

    Note:
        The last swing is only known after the price moved ```threshold```
        percent away from it, and the signal is on that bar. So the results
        are suitable for backtesting.
    """
    # Validate
    threshold = v_pos_default(threshold, 5.0)
    tolerance = v_pos_default(tolerance, 3.0)
    scalar = v_scalar(scalar, 100.0)
    data = v_arrays(2, high, low)
    if data is None:
        return

    # Calculate
    h, l = data
    swings = swing_points(h, l, threshold, 3)
    p, _, kind, _ = swings
    level = similar(p[0], p[2], tolerance / 100)
    result = _signal(level & (kind < 0), level & (kind > 0), swings)

    # Offset, Fill, Name and Category
    return finish(
        scalar * result, f"DOUBLE_{threshold}_{tolerance}", "pattern",
        high.index, offset, kwargs
    )


def chart_triple(
    high: Series, low: Series, threshold: IntFloat = None,
    tolerance: IntFloat = None, scalar: IntFloat = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Chart Pattern: Triple Top and Triple Bottom

    Three swing highs, or three swing lows, at about the same price.

    Sources:
        * Robert D. Edwards and John Magee, "Technical Analysis of Stock
          Trends", 1948

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        threshold (float): Percent that the price moves back after a swing.
            Default: ```5.0```
        tolerance (float): Difference of prices that are still about the same,
            in percent. Default: ```3.0```
        scalar (float): Value of a sign of rising prices, and with a minus sign
            of falling prices. Default: ```100.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column

    Note:
        The last swing is only known after the price moved ```threshold```
        percent away from it, and the signal is on that bar. So the results
        are suitable for backtesting.
    """
    # Validate
    threshold = v_pos_default(threshold, 5.0)
    tolerance = v_pos_default(tolerance, 3.0)
    scalar = v_scalar(scalar, 100.0)
    data = v_arrays(2, high, low)
    if data is None:
        return

    # Calculate
    h, l = data
    swings = swing_points(h, l, threshold, 5)
    p, _, kind, _ = swings
    level = similar(p[0], p[2], tolerance / 100) \
        & similar(p[2], p[4], tolerance / 100)
    result = _signal(level & (kind < 0), level & (kind > 0), swings)

    # Offset, Fill, Name and Category
    return finish(
        scalar * result, f"TRIPLE_{threshold}_{tolerance}", "pattern",
        high.index, offset, kwargs
    )


def chart_head_shoulders(
    high: Series, low: Series, threshold: IntFloat = None,
    tolerance: IntFloat = None, scalar: IntFloat = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Chart Pattern: Head and Shoulders

    Three swing highs with the highest one in the middle, two shoulders of
    about the same height, and two lows between them at about the same price.
    The inverse pattern is a sign of rising prices.

    Sources:
        * Robert D. Edwards and John Magee, "Technical Analysis of Stock
          Trends", 1948

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        threshold (float): Percent that the price moves back after a swing.
            Default: ```5.0```
        tolerance (float): Difference of prices that are still about the same,
            in percent. Default: ```3.0```
        scalar (float): Value of a sign of rising prices, and with a minus sign
            of falling prices. Default: ```100.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column

    Note:
        The last swing is only known after the price moved ```threshold```
        percent away from it, and the signal is on that bar. So the results
        are suitable for backtesting.
    """
    # Validate
    threshold = v_pos_default(threshold, 5.0)
    tolerance = v_pos_default(tolerance, 3.0)
    scalar = v_scalar(scalar, 100.0)
    data = v_arrays(2, high, low)
    if data is None:
        return

    # Calculate
    h, l = data
    swings = swing_points(h, l, threshold, 5)
    p, _, kind, _ = swings
    frame = similar(p[0], p[4], tolerance / 100) \
        & similar(p[1], p[3], tolerance / 100)
    head = p[2]
    result = _signal(
        frame & (kind < 0) & (head < minimum(p[0], p[4])),
        frame & (kind > 0) & (head > maximum(p[0], p[4])), swings
    )

    # Offset, Fill, Name and Category
    return finish(
        scalar * result, f"HNS_{threshold}_{tolerance}", "pattern", high.index,
        offset, kwargs
    )


def chart_rectangle(
    high: Series, low: Series, threshold: IntFloat = None,
    tolerance: IntFloat = None, scalar: IntFloat = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Chart Pattern: Rectangle

    The last two highs are at about the same price, and the last two lows too.
    It expects that the price returns to the middle: up after a low and down
    after a high.

    Sources:
        * Robert D. Edwards and John Magee, "Technical Analysis of Stock
          Trends", 1948

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        threshold (float): Percent that the price moves back after a swing.
            Default: ```5.0```
        tolerance (float): Difference of prices that are still about the same,
            in percent. Default: ```3.0```
        scalar (float): Value of a sign of rising prices, and with a minus sign
            of falling prices. Default: ```100.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column

    Note:
        The last swing is only known after the price moved ```threshold```
        percent away from it, and the signal is on that bar. So the results
        are suitable for backtesting.
    """
    # Validate
    threshold = v_pos_default(threshold, 5.0)
    tolerance = v_pos_default(tolerance, 3.0)
    scalar = v_scalar(scalar, 100.0)
    data = v_arrays(2, high, low)
    if data is None:
        return

    # Calculate
    h, l = data
    swings = swing_points(h, l, threshold, 4)
    p, _, kind, _ = swings
    level = similar(p[0], p[2], tolerance / 100) \
        & similar(p[1], p[3], tolerance / 100)
    result = _signal(level & (kind < 0), level & (kind > 0), swings)

    # Offset, Fill, Name and Category
    return finish(
        scalar * result, f"RECT_{threshold}_{tolerance}", "pattern",
        high.index, offset, kwargs
    )


def chart_triangle(
    high: Series, low: Series, threshold: IntFloat = None,
    tolerance: IntFloat = None, scalar: IntFloat = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Chart Pattern: Triangle

    The highs and lows get nearer to each other. An ascending triangle has flat
    highs and rising lows and is a sign of rising prices, a descending one is
    the opposite. A symmetrical one has the direction away from the last swing.

    Sources:
        * Robert D. Edwards and John Magee, "Technical Analysis of Stock
          Trends", 1948

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        threshold (float): Percent that the price moves back after a swing.
            Default: ```5.0```
        tolerance (float): Difference of prices that are still about the same,
            in percent. Default: ```3.0```
        scalar (float): Value of a sign of rising prices, and with a minus sign
            of falling prices. Default: ```100.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column

    Note:
        The last swing is only known after the price moved ```threshold```
        percent away from it, and the signal is on that bar. So the results
        are suitable for backtesting.
    """
    # Validate
    threshold = v_pos_default(threshold, 5.0)
    tolerance = v_pos_default(tolerance, 3.0)
    scalar = v_scalar(scalar, 100.0)
    data = v_arrays(2, high, low)
    if data is None:
        return

    # Calculate
    h, l = data
    swings = swing_points(h, l, threshold, 4)
    p, _, kind, _ = swings
    part = tolerance / 100
    top, last_top, bottom, last_bottom = _legs(p, kind)
    flat_top = similar(top, last_top, part)
    flat_bottom = similar(bottom, last_bottom, part)
    rising = bottom > last_bottom * (1 + part)
    falling = top < last_top * (1 - part)
    both = rising & falling & ~flat_bottom
    result = _signal(
        (flat_top & rising) | (both & (kind < 0)),
        (flat_bottom & falling) | (both & (kind > 0)), swings
    )

    # Offset, Fill, Name and Category
    return finish(
        scalar * result, f"TRIANGLE_{threshold}_{tolerance}", "pattern",
        high.index, offset, kwargs
    )


def chart_wedge(
    high: Series, low: Series, threshold: IntFloat = None,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Chart Pattern: Wedge

    The highs and the lows move in the same direction and get nearer to each
    other. A rising wedge is a sign of falling prices, and a falling wedge of
    rising prices.

    Sources:
        * Robert D. Edwards and John Magee, "Technical Analysis of Stock
          Trends", 1948

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        threshold (float): Percent that the price moves back after a swing.
            Default: ```5.0```
        scalar (float): Value of a sign of rising prices, and with a minus sign
            of falling prices. Default: ```100.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column

    Note:
        The last swing is only known after the price moved ```threshold```
        percent away from it, and the signal is on that bar. So the results
        are suitable for backtesting.
    """
    # Validate
    threshold = v_pos_default(threshold, 5.0)
    scalar = v_scalar(scalar, 100.0)
    data = v_arrays(2, high, low)
    if data is None:
        return

    # Calculate
    h, l = data
    swings = swing_points(h, l, threshold, 4)
    p, _, kind, _ = swings
    top, last_top, bottom, last_bottom = _legs(p, kind)
    top_change, bottom_change = top - last_top, bottom - last_bottom
    result = _signal(
        (bottom_change < 0) & (top_change < bottom_change),
        (top_change > 0) & (bottom_change > top_change), swings
    )

    # Offset, Fill, Name and Category
    return finish(
        scalar * result, f"WEDGE_{threshold}", "pattern", high.index, offset,
        kwargs
    )


def chart_flag(
    high: Series, low: Series, threshold: IntFloat = None,
    retrace: IntFloat = None, scalar: IntFloat = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Chart Pattern: Flag

    A large move, the pole, and then a move back of less than a part of it. It
    expects that the first move continues.

    Sources:
        * Robert D. Edwards and John Magee, "Technical Analysis of Stock
          Trends", 1948

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        threshold (float): Percent that the price moves back after a swing.
            Default: ```5.0```
        retrace (float): Largest part of the pole that the price moves back.
            Default: ```0.5```
        scalar (float): Value of a sign of rising prices, and with a minus sign
            of falling prices. Default: ```100.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column

    Note:
        The last swing is only known after the price moved ```threshold```
        percent away from it, and the signal is on that bar. So the results
        are suitable for backtesting.
    """
    # Validate
    threshold = v_pos_default(threshold, 5.0)
    retrace = v_pos_default(retrace, 0.5)
    scalar = v_scalar(scalar, 100.0)
    data = v_arrays(2, high, low)
    if data is None:
        return

    # Calculate
    h, l = data
    swings = swing_points(h, l, threshold, 3)
    p, _, kind, _ = swings
    pole, back = abs(p[1] - p[2]), abs(p[0] - p[1])
    flag = back < retrace * pole
    result = _signal(flag & (kind < 0), flag & (kind > 0), swings)

    # Offset, Fill, Name and Category
    return finish(
        scalar * result, f"FLAG_{threshold}_{retrace}", "pattern", high.index,
        offset, kwargs
    )
