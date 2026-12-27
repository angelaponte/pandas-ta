# -*- coding: utf-8 -*-
# Adapted from Wickra (MIT License), rewritten in Python with changes. See
# THIRD_PARTY_LICENSES.
"""Harmonic patterns from the R community"""
from numpy import isnan, nan, where
from pandas import Series
from pandas_ta._typing import Array, DictLike, Int, IntFloat, List, Tuple
from pandas_ta.utils import v_pos_default, v_scalar
from pandas_ta.utils._arrays import v_arrays
from pandas_ta.utils._pivots import similar, swing_points
from pandas_ta.utils._result import finish

__all__ = [
    "harmonic_abcd",
    "harmonic_bat",
    "harmonic_butterfly",
    "harmonic_crab",
    "harmonic_cypher",
    "harmonic_gartley",
    "harmonic_shark",
    "harmonic_three_drives",
]


def _signal(bullish: Array, bearish: Array, swings: List[Array]) -> Array:
    """1 or -1 on the bar where the last swing is known, otherwise 0. It is
    empty until there are enough swings."""
    prices, _, _, known = swings
    result = known * (1.0 * bullish - 1.0 * (bearish & ~bullish))
    return where(isnan(prices[-1]), nan, result)


def _within(*ratios: Tuple) -> Array:
    """Whether every distance divided by another is between two limits"""
    result = True
    for a, b, low, high in ratios:
        result = result & (a >= low * b) & (a <= high * b)
    return result


def harmonic_abcd(
    high: Series, low: Series, threshold: IntFloat = None,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Harmonic Pattern: AB=CD

    The first and the last leg have about the same length, with a correction
    between them. The end is a sign of rising prices if it is a low, and of
    falling prices if it is a high.

    Sources:
        * H. M. Gartley, "Profits in the Stock Market", 1935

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
    ab, bc, cd = abs(p[2] - p[3]), abs(p[1] - p[2]), abs(p[0] - p[1])
    found = similar(ab, cd, 0.1) \
        & _within((bc, ab, 0.382, 0.886), (cd, bc, 1.13, 2.618))
    result = _signal(found & (kind < 0), found & (kind > 0), swings)

    # Offset, Fill, Name and Category
    return finish(
        scalar * result, f"ABCD_{threshold}", "pattern", high.index, offset,
        kwargs
    )


def harmonic_bat(
    high: Series, low: Series, threshold: IntFloat = None,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Harmonic Pattern: Bat

    A small correction B and a deep end D at 0.886 of the first leg. The end is
    a sign of rising prices if it is a low, and of falling prices if it is a
    high.

    Sources:
        * Scott M. Carney, "Harmonic Trading, Volume One", 2010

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
    swings = swing_points(h, l, threshold, 5)
    p, _, kind, _ = swings
    xa = abs(p[4] - p[3])
    ab = abs(p[3] - p[2])
    bc = abs(p[2] - p[1])
    cd = abs(p[1] - p[0])
    ad = abs(p[3] - p[0])
    found = _within(
        (ab, xa, 0.382, 0.5), (bc, ab, 0.382, 0.886),
        (cd, bc, 1.618, 2.618), (ad, xa, 0.84, 0.93)
    )
    result = _signal(found & (kind < 0), found & (kind > 0), swings)

    # Offset, Fill, Name and Category
    return finish(
        scalar * result, f"BAT_{threshold}", "pattern", high.index, offset,
        kwargs
    )


def harmonic_butterfly(
    high: Series, low: Series, threshold: IntFloat = None,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Harmonic Pattern: Butterfly

    A correction B at 0.786 of the first leg, and an end D beyond its start.
    The end is a sign of rising prices if it is a low, and of falling prices if
    it is a high.

    Sources:
        * Larry Pesavento, "Fibonacci Ratios with Pattern Recognition",
          1997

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
    swings = swing_points(h, l, threshold, 5)
    p, _, kind, _ = swings
    xa = abs(p[4] - p[3])
    ab = abs(p[3] - p[2])
    bc = abs(p[2] - p[1])
    cd = abs(p[1] - p[0])
    ad = abs(p[3] - p[0])
    found = _within(
        (ab, xa, 0.74, 0.84), (bc, ab, 0.382, 0.886),
        (cd, bc, 1.618, 2.618), (ad, xa, 1.27, 1.618)
    )
    result = _signal(found & (kind < 0), found & (kind > 0), swings)

    # Offset, Fill, Name and Category
    return finish(
        scalar * result, f"BUTTERFLY_{threshold}", "pattern", high.index,
        offset, kwargs
    )


def harmonic_crab(
    high: Series, low: Series, threshold: IntFloat = None,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Harmonic Pattern: Crab

    The pattern with the most distant end D, at 1.618 times the first leg. The
    end is a sign of rising prices if it is a low, and of falling prices if it
    is a high.

    Sources:
        * Scott M. Carney, "Harmonic Trading, Volume One", 2010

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
    swings = swing_points(h, l, threshold, 5)
    p, _, kind, _ = swings
    xa = abs(p[4] - p[3])
    ab = abs(p[3] - p[2])
    bc = abs(p[2] - p[1])
    cd = abs(p[1] - p[0])
    ad = abs(p[3] - p[0])
    found = _within(
        (ab, xa, 0.382, 0.618), (bc, ab, 0.382, 0.886),
        (cd, bc, 2.24, 3.618), (ad, xa, 1.55, 1.65)
    )
    result = _signal(found & (kind < 0), found & (kind > 0), swings)

    # Offset, Fill, Name and Category
    return finish(
        scalar * result, f"CRAB_{threshold}", "pattern", high.index, offset,
        kwargs
    )


def harmonic_cypher(
    high: Series, low: Series, threshold: IntFloat = None,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Harmonic Pattern: Cypher

    Darren Oglesbee's pattern: C is beyond the first leg, and D at 0.786 of the
    distance from X to C. The end is a sign of rising prices if it is a low,
    and of falling prices if it is a high.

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
    swings = swing_points(h, l, threshold, 5)
    p, _, kind, _ = swings
    xa = abs(p[4] - p[3])
    ab = abs(p[3] - p[2])
    cd = abs(p[1] - p[0])
    xc = abs(p[4] - p[1])
    found = _within(
        (ab, xa, 0.382, 0.618), (xc, xa, 1.272, 1.414),
        (cd, xc, 0.74, 0.83)
    )
    result = _signal(found & (kind < 0), found & (kind > 0), swings)

    # Offset, Fill, Name and Category
    return finish(
        scalar * result, f"CYPHER_{threshold}", "pattern", high.index, offset,
        kwargs
    )


def harmonic_gartley(
    high: Series, low: Series, threshold: IntFloat = None,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Harmonic Pattern: Gartley

    A correction B at 0.618 of the first leg and an end D at 0.786 of it. The
    end is a sign of rising prices if it is a low, and of falling prices if it
    is a high.

    Sources:
        * H. M. Gartley, "Profits in the Stock Market", 1935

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
    swings = swing_points(h, l, threshold, 5)
    p, _, kind, _ = swings
    xa = abs(p[4] - p[3])
    ab = abs(p[3] - p[2])
    bc = abs(p[2] - p[1])
    cd = abs(p[1] - p[0])
    ad = abs(p[3] - p[0])
    found = _within(
        (ab, xa, 0.55, 0.7), (bc, ab, 0.382, 0.886),
        (cd, bc, 1.13, 1.618), (ad, xa, 0.74, 0.84)
    )
    result = _signal(found & (kind < 0), found & (kind > 0), swings)

    # Offset, Fill, Name and Category
    return finish(
        scalar * result, f"GARTLEY_{threshold}", "pattern", high.index, offset,
        kwargs
    )


def harmonic_shark(
    high: Series, low: Series, threshold: IntFloat = None,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Harmonic Pattern: Shark

    Each of the second and third leg is longer than the one before, and the end
    D is near the start X. The end is a sign of rising prices if it is a low,
    and of falling prices if it is a high.

    Sources:
        * Scott M. Carney, "Harmonic Trading, Volume Three", 2016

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
    swings = swing_points(h, l, threshold, 5)
    p, _, kind, _ = swings
    xa = abs(p[4] - p[3])
    ab = abs(p[3] - p[2])
    bc = abs(p[2] - p[1])
    cd = abs(p[1] - p[0])
    ad = abs(p[3] - p[0])
    found = _within(
        (ab, xa, 1.13, 1.618), (bc, ab, 1.618, 2.24),
        (cd, bc, 0.382, 0.886), (ad, xa, 0.886, 1.13)
    )
    result = _signal(found & (kind < 0), found & (kind > 0), swings)

    # Offset, Fill, Name and Category
    return finish(
        scalar * result, f"SHARK_{threshold}", "pattern", high.index, offset,
        kwargs
    )


def harmonic_three_drives(
    high: Series, low: Series, threshold: IntFloat = None,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Harmonic Pattern: Three Drives

    Three moves in the same direction with about the same length, and similar
    corrections between them. The end is a sign of rising prices if it is a
    low, and of falling prices if it is a high.

    Sources:
        * Robert Prechter, "Elliott Wave Principle"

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
    swings = swing_points(h, l, threshold, 7)
    p, _, kind, _ = swings
    back3, back2, back1 = [abs(p[i] - p[i + 1]) for i in (1, 3, 5)]
    drive3, drive2, drive1 = [abs(p[i] - p[i + 1]) for i in (0, 2, 4)]
    found = _within(
        (drive1, back1, 1.13, 1.75), (drive2, back2, 1.13, 1.75),
        (drive3, back3, 1.13, 1.75)
    )
    found &= similar(drive1, drive2, 0.2) & similar(drive2, drive3, 0.2)
    found &= similar(back1, back2, 0.3) & similar(back2, back3, 0.3)
    result = _signal(found & (kind < 0), found & (kind > 0), swings)

    # Offset, Fill, Name and Category
    return finish(
        scalar * result, f"DRIVES_{threshold}", "pattern", high.index, offset,
        kwargs
    )
