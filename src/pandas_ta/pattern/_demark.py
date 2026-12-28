# -*- coding: utf-8 -*-
# Adapted from Wickra (MIT License), rewritten in Python with changes. See
# THIRD_PARTY_LICENSES.
"""Tom DeMark's indicators from the R community"""
from numba import njit
from numpy import full, isnan, maximum, minimum, nan, sign, where
from pandas import DataFrame, Series
from pandas_ta._typing import Array, DictLike, Int, IntFloat
from pandas_ta.utils import v_bool, v_pos_default, v_scalar
from pandas_ta.utils._arrays import (
    divide,
    nb_true_range,
    shift,
    sma,
    total,
    v_arrays
)
from pandas_ta.utils._pivots import nb_is_swing, on_valid
from pandas_ta.utils._result import finish

__all__ = [
    "td_camouflage",
    "td_clop",
    "td_clopwin",
    "td_demarker",
    "td_differential",
    "td_dwave",
    "td_lines",
    "td_ma",
    "td_open",
    "td_pressure",
    "td_propulsion",
    "td_range",
    "td_rei",
    "td_risk",
    "td_sequential",
    "td_trap",
]


def _signal(bullish: Array, bearish: Array, *data: Array) -> Array:
    """1 or -1, otherwise 0. It is empty if any value is missing."""
    result = 1.0 * bullish - 1.0 * (bearish & ~bullish)
    return where(isnan(sum(data)), nan, result)


def td_camouflage(
    open_: Series, high: Series, low: Series, close: Series,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """TD Camouflage

    A bar that closes below the previous ```close``` but above its own
    ```open```, with a lower ```low```, hides that there are buyers. The
    opposite hides sellers.

    Sources:
        * Tom DeMark, "New Market Timing Techniques", 1997

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        scalar (float): Value of a sign of rising prices, and with a minus sign
            of falling prices. Default: ```100.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    scalar = v_scalar(scalar, 100.0)
    data = v_arrays(2, open_, high, low, close)
    if data is None:
        return

    # Calculate
    o, h, l, c = data
    last_h, last_l, last_c = shift(h), shift(l), shift(c)
    bullish = (c < last_c) & (c > o) & (l < last_l)
    bearish = (c > last_c) & (c < o) & (h > last_h)
    result = _signal(bullish, bearish, last_h, last_l, last_c, o, h, l, c)

    # Offset, Fill, Name and Category
    return finish(scalar * result, "TDCAMO", "pattern", open_.index, offset, kwargs)


def td_clop(
    open_: Series, close: Series, scalar: IntFloat = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """TD CLOP

    The body of the bar starts on one side of the previous body and ends on the
    other side.

    Sources:
        * Tom DeMark, "New Market Timing Techniques", 1997

    Parameters:
        open_ (pd.Series): ```open``` Series
        close (pd.Series): ```close``` Series
        scalar (float): Value of a sign of rising prices, and with a minus sign
            of falling prices. Default: ```100.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    scalar = v_scalar(scalar, 100.0)
    data = v_arrays(2, open_, close)
    if data is None:
        return

    # Calculate
    o, c = data
    top = maximum(shift(o), shift(c))
    bottom = minimum(shift(o), shift(c))
    bullish, bearish = (o < bottom) & (c > top), (o > top) & (c < bottom)

    # Offset, Fill, Name and Category
    return finish(
        scalar * _signal(bullish, bearish, top, o, c), "TDCLOP", "pattern",
        open_.index, offset, kwargs
    )


def td_clopwin(
    open_: Series, close: Series, scalar: IntFloat = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """TD CLOPWIN

    The body of the bar is inside of the previous body. Its direction is the
    one of the bar.

    Sources:
        * Tom DeMark, "New Market Timing Techniques", 1997

    Parameters:
        open_ (pd.Series): ```open``` Series
        close (pd.Series): ```close``` Series
        scalar (float): Value of a sign of rising prices, and with a minus sign
            of falling prices. Default: ```100.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    scalar = v_scalar(scalar, 100.0)
    data = v_arrays(2, open_, close)
    if data is None:
        return

    # Calculate
    o, c = data
    top = maximum(shift(o), shift(c))
    bottom = minimum(shift(o), shift(c))
    inside = (minimum(o, c) >= bottom) & (maximum(o, c) <= top)

    # Offset, Fill, Name and Category
    return finish(
        scalar * _signal(inside & (c >= o), inside & (c < o), top, o, c),
        "TDCLOPWIN", "pattern", open_.index, offset, kwargs
    )


def td_differential(
    high: Series, low: Series, close: Series, scalar: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """TD Differential

    Two lower closes in a row, but with more pressure to buy and less to sell
    than on the previous bar. The opposite is a sign of falling prices.

    Sources:
        * Tom DeMark, "New Market Timing Techniques", 1997

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        scalar (float): Value of a sign of rising prices, and with a minus sign
            of falling prices. Default: ```100.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    scalar = v_scalar(scalar, 100.0)
    data = v_arrays(3, high, low, close)
    if data is None:
        return

    # Calculate
    h, l, c = data
    last, change = shift(c), c - shift(c)
    buying, selling = c - minimum(l, last), maximum(h, last) - c
    more, less = buying - shift(buying), selling - shift(selling)
    falling = (change < 0) & (shift(change) < 0)
    rising = (change > 0) & (shift(change) > 0)
    bullish = falling & (more > 0) & (less < 0)
    bearish = rising & (less > 0) & (more < 0)

    # Offset, Fill, Name and Category
    return finish(
        scalar * _signal(bullish, bearish, more, less, shift(change)),
        "TDDIFF", "pattern", high.index, offset, kwargs
    )


def td_open(
    open_: Series, high: Series, low: Series, scalar: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """TD Open

    The bar opens below the previous ```low``` and then trades above it, or it
    opens above the previous ```high``` and then trades below it.

    Sources:
        * Tom DeMark, "New Market Timing Techniques", 1997

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        scalar (float): Value of a sign of rising prices, and with a minus sign
            of falling prices. Default: ```100.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    scalar = v_scalar(scalar, 100.0)
    data = v_arrays(2, open_, high, low)
    if data is None:
        return

    # Calculate
    o, h, l = data
    top, bottom = shift(h), shift(l)
    bullish, bearish = (o < bottom) & (h > bottom), (o > top) & (l < top)

    # Offset, Fill, Name and Category
    return finish(
        scalar * _signal(bullish, bearish, top, bottom, o, h, l), "TDOPEN",
        "pattern", open_.index, offset, kwargs
    )


def td_propulsion(
    open_: Series, high: Series, low: Series, close: Series,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """TD Propulsion

    The bar opens at or above the previous ```close``` and closes above the
    previous ```high```, or the opposite.

    Sources:
        * Tom DeMark, "New Market Timing Techniques", 1997

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        scalar (float): Value of a sign of rising prices, and with a minus sign
            of falling prices. Default: ```100.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    scalar = v_scalar(scalar, 100.0)
    data = v_arrays(2, open_, high, low, close)
    if data is None:
        return

    # Calculate
    o, h, l, c = data
    top, bottom, last = shift(h), shift(l), shift(c)
    bullish, bearish = (o >= last) & (c > top), (o <= last) & (c < bottom)

    # Offset, Fill, Name and Category
    return finish(
        scalar * _signal(bullish, bearish, top, bottom, last, o, c), "TDPROP",
        "pattern", open_.index, offset, kwargs
    )


def td_trap(
    high: Series, low: Series, close: Series, scalar: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """TD Trap

    The previous bar was inside of the range of the one before, and the
    ```close``` is above its ```high``` or below its ```low```.

    Sources:
        * Tom DeMark, "New Market Timing Techniques", 1997

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        scalar (float): Value of a sign of rising prices, and with a minus sign
            of falling prices. Default: ```100.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    scalar = v_scalar(scalar, 100.0)
    data = v_arrays(3, high, low, close)
    if data is None:
        return

    # Calculate
    h, l, c = data
    top, bottom = shift(h), shift(l)
    inside = (top < shift(top)) & (bottom > shift(bottom))
    bullish, bearish = inside & (c > top), inside & (c < bottom)
    result = _signal(bullish, bearish, shift(top), shift(bottom), top, bottom, c)

    # Offset, Fill, Name and Category
    return finish(scalar * result, "TDTRAP", "pattern", high.index, offset, kwargs)


def td_demarker(
    high: Series, low: Series, length: Int = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """TD DeMarker

    The part of the moves beyond the previous range that went up, from 0 to 1.
    Below 0.3 the price is oversold and above 0.7 overbought.

    Sources:
        * Tom DeMark, "The New Science of Technical Analysis", 1994

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        length (int): The period. Default: ```13```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 13)
    data = v_arrays(length+1, high, low)
    if data is None:
        return

    # Calculate
    h, l = data
    up, down = h - shift(h), shift(l) - l
    missing = isnan(up + down)
    up = total(where(missing, nan, maximum(up, 0)), length)
    down = total(where(missing, nan, maximum(down, 0)), length)

    # Offset, Fill, Name and Category
    return finish(
        divide(up, up + down, 0.5), f"DEM_{length}", "pattern", high.index,
        offset, kwargs
    )


def td_rei(
    high: Series, low: Series, close: Series, length: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """TD Range Expansion Index

    The changes of the highs and lows over two bars as a percentage of their
    size, from -100 to 100. The changes of a strong trend, where the bars do
    not overlap with the earlier ones, count as 0.

    Sources:
        * Tom DeMark, "The New Science of Technical Analysis", 1994

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```5```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 5)
    data = v_arrays(length+8, high, low, close)
    if data is None:
        return

    # Calculate
    h, l, c = data
    high_change, low_change = h - shift(h, 2), l - shift(l, 2)
    overlap = ((h >= shift(l, 5)) | (h >= shift(l, 6))) \
        & ((l <= shift(h, 5)) | (l <= shift(h, 6)))
    before = ((shift(h, 2) >= shift(c, 7)) | (shift(h, 2) >= shift(c, 8))) \
        & ((shift(l, 2) <= shift(c, 7)) | (shift(l, 2) <= shift(c, 8)))
    change = where(overlap | before, high_change + low_change, 0.0)
    missing = isnan(shift(c, 8) + shift(h + l, 6) + high_change + low_change)
    change = where(missing, nan, change)
    size = where(missing, nan, abs(high_change) + abs(low_change))

    # Offset, Fill, Name and Category
    return finish(
        100 * divide(total(change, length), total(size, length), 0),
        f"REI_{length}", "pattern", high.index, offset, kwargs
    )


def td_pressure(
    open_: Series, high: Series, low: Series, close: Series, volume: Series,
    length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """TD Pressure

    The volume multiplied by the part of the range between ```open``` and
    ```close```, in percent of all the volume of the period.

    Sources:
        * Tom DeMark, "New Market Timing Techniques", 1997

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        volume (pd.Series): ```volume``` Series
        length (int): The period. Default: ```13```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 13)
    data = v_arrays(length, open_, high, low, close, volume)
    if data is None:
        return

    # Calculate
    o, h, l, c, v = data
    flow = v * divide(c - o, h - l, 0)

    # Offset, Fill, Name and Category
    return finish(
        100 * divide(total(flow, length), total(v, length), 0),
        f"TDP_{length}", "pattern", open_.index, offset, kwargs
    )


def td_ma(
    high: Series, low: Series, fast: Int = None, slow: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """TD Moving Averages

    Two averages of the middle of the bars. The market rises while the fast one
    is above the slow one.

    Sources:
        * Tom DeMark, "New Market Timing Techniques", 1997

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        fast (int): Bars of the fast average. Default: ```5```
        slow (int): Bars of the slow average. Default: ```13```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: fast and slow average
    """
    # Validate
    fast = v_pos_default(fast, 5)
    slow = v_pos_default(slow, 13)
    data = v_arrays(max(fast,slow), high, low)
    if data is None:
        return

    # Calculate
    h, l = data
    middle = (h + l) / 2

    # Offset, Fill, Name and Category
    data = {
        f"TDMAf_{fast}_{slow}": sma(middle, fast),
        f"TDMAs_{fast}_{slow}": sma(middle, slow)
    }
    return finish(
        data, f"TDMA_{fast}_{slow}", "pattern", high.index, offset, kwargs
    )


def td_range(
    open_: Series, high: Series, low: Series, close: Series,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """TD Range Projection

    The expected ```high``` and ```low``` of the next bar, from the direction
    of this one.

    Sources:
        * Tom DeMark, "The New Science of Technical Analysis", 1994

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: expected low and high
    """
    # Validate
    data = v_arrays(1, open_, high, low, close)
    if data is None:
        return

    # Calculate
    o, h, l, c = data
    pivot = h + l + c + where(c > o, h, where(c < o, l, c))
    pivot = where(isnan(o), nan, pivot) / 2

    # Offset, Fill, Name and Category
    data = {
        "TDRPl": pivot - h,
        "TDRPh": pivot - l
    }
    return finish(data, "TDRP", "pattern", open_.index, offset, kwargs)


def td_dwave(
    high: Series, low: Series, length: Int = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """TD D-Wave

    The number of the wave from 1 to 8, which increases with every new swing
    high or low.

    Sources:
        * Jason Perl, "DeMark Indicators", 2008

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        length (int): Bars before and after a swing. Default: ```5```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column

    Note:
        A swing is only known ```length``` bars later, and it is only used
        from then on. So the results are suitable for backtesting.
    """
    # Validate
    length = v_pos_default(length, 5)
    data = v_arrays(2*length+1, high, low)
    if data is None:
        return

    # Calculate
    h, l = data

    # Offset, Fill, Name and Category
    return finish(
        on_valid(nb_dwave, h, l, args=(length,)), f"TDDW_{length}", "pattern",
        high.index, offset, kwargs
    )


@njit(cache=True)
def nb_dwave(high, low, n):
    result = full(high.size, nan)
    wave, kind = 0, 0
    for i in range(2 * n, high.size):
        top = nb_is_swing(high, i - n, n, n, 1)
        bottom = nb_is_swing(low, i - n, n, n, -1)
        if top != bottom:
            new_kind = 1 if top else -1
            if new_kind != kind:
                wave, kind = wave % 8 + 1, new_kind
        if wave > 0:
            result[i] = wave
    return result


def td_sequential(
    high: Series, low: Series, close: Series, lookback: Int = None,
    setup: Int = None, count_lookback: Int = None, countdown: Int = None,
    combo: bool = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """TD Sequential

    Setup and countdown. The setup counts the closes in a row that are below
    the one 4 bars before, or above it with a minus sign. After 9 of them, the
    countdown counts the closes that are not above the low 2 bars before, or
    not below the high with a minus sign. The 13th one also has to be beyond
    the ```close``` of the 8th. Then a trend can end: positive numbers are a
    sign of rising prices.

    Sources:
        * Tom DeMark, "The New Science of Technical Analysis", 1994

    See Also:
        ```td_seq``` for only the setup

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        lookback (int): Compare each ```close``` of the setup with the one this
            many bars before. Default: ```4```
        setup (int): Bars of the setup. Default: ```9```
        count_lookback (int): Compare each ```close``` of the countdown with
            the range this many bars before. Default: ```2```
        countdown (int): Bars of the countdown. Default: ```13```
        combo (bool): TD Combo: for the countdown, the ```close``` and the
            ```low``` also have to be lower than on the previous bar, or the
            ```high``` higher. Default: ```False```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns: setup, countdown, and the direction of the
            countdown: 1 if it is a sign of rising prices, -1 or 0

    Note:
        The countdown keeps its last number until a setup in the other
        direction is complete. So the signal is the first bar with it.
    """
    # Validate
    lookback = v_pos_default(lookback, 4)
    setup = v_pos_default(setup, 9)
    count_lookback = v_pos_default(count_lookback, 2)
    countdown = v_pos_default(countdown, 13)
    combo = v_bool(combo, False)
    data = v_arrays(max(lookback,count_lookback)+1, high, low, close)
    if data is None:
        return

    # Calculate
    h, l, c = data
    settings = lookback, setup, count_lookback, countdown, combo
    data = on_valid(nb_sequential, h, l, c, args=settings)
    kind = "TDCOMBO" if combo else "TDSEQ"
    _props = f"_{lookback}_{setup}_{count_lookback}_{countdown}"

    # Offset, Fill, Name and Category
    data = {
        f"{kind}s{_props}": data[0],
        f"{kind}c{_props}": data[1],
        f"{kind}d{_props}": data[2]
    }
    return finish(data, f"{kind}{_props}", "pattern", high.index, offset, kwargs)


@njit(cache=True)
def nb_sequential(high, low, close, lookback, target, back, last, combo):
    result = full((3, close.size), nan)
    setup = count = 0
    direction, limit = 0, nan
    for i in range(max(lookback, back), close.size):
        side = int(sign(close[i - lookback] - close[i]))
        setup = side * min(max(setup * side, 0) + 1, target)
        if abs(setup) == target:
            if side != direction:
                count, limit = 0, nan
            direction = side

        # With a direction of -1 everything has the opposite sign
        d = direction
        best, worst = (low, high) if d > 0 else (high, low)
        ok = d != 0 and count < last and d * close[i] <= d * best[i - back]
        if ok and combo:
            ok = d * best[i] <= d * best[i - 1] and d * close[i] < d * close[i - 1]
        elif ok and count + 1 == last and not isnan(limit):
            ok = d * best[i] <= d * limit
        if ok:
            count += 1
            if count + 5 == last:
                limit = close[i]
        result[0, i], result[1, i], result[2, i] = setup, d * count, d
    return result


def td_lines(
    high: Series, low: Series, close: Series, lookback: Int = None,
    setup: Int = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """TD Lines (TDST)

    The highest ```high``` of the last setup of falling closes is the
    resistance, and the lowest ```low``` of the last setup of rising closes the
    support. See ```td_sequential``` for the setup.

    Sources:
        * Tom DeMark, "The New Science of Technical Analysis", 1994

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        lookback (int): Compare each ```close``` with the one this many bars
            before. Default: ```4```
        setup (int): Bars of the setup. Default: ```9```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: support and resistance
    """
    # Validate
    lookback = v_pos_default(lookback, 4)
    setup = v_pos_default(setup, 9)
    data = v_arrays(lookback+setup, high, low, close)
    if data is None:
        return

    # Calculate
    h, l, c = data
    data = on_valid(nb_setup_levels, h, l, c, args=(lookback, setup))

    # Offset, Fill, Name and Category
    data = {
        f"TDSTs_{lookback}_{setup}": data[0],
        f"TDSTr_{lookback}_{setup}": data[1]
    }
    return finish(
        data, f"TDST_{lookback}_{setup}", "pattern", high.index, offset, kwargs
    )


def td_risk(
    high: Series, low: Series, close: Series, lookback: Int = None,
    setup: Int = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """TD Risk Level

    The levels for a stop after a setup. For falling closes, it is the lowest
    ```low``` of the setup minus the true range of its bar, and for rising ones
    the highest ```high``` plus the true range. See ```td_sequential``` for the
    setup.

    Sources:
        * Tom DeMark, "The New Science of Technical Analysis", 1994

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        lookback (int): Compare each ```close``` with the one this many bars
            before. Default: ```4```
        setup (int): Bars of the setup. Default: ```9```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: level below the price and level above the
            price
    """
    # Validate
    lookback = v_pos_default(lookback, 4)
    setup = v_pos_default(setup, 9)
    data = v_arrays(lookback+setup, high, low, close)
    if data is None:
        return

    # Calculate
    h, l, c = data
    data = on_valid(nb_setup_levels, h, l, c, args=(lookback, setup))

    # Offset, Fill, Name and Category
    data = {
        f"TDRL_{lookback}_{setup}": data[2],
        f"TDRS_{lookback}_{setup}": data[3]
    }
    return finish(
        data, f"TDRISK_{lookback}_{setup}", "pattern", high.index, offset,
        kwargs
    )


@njit(cache=True)
def nb_setup_levels(high, low, close, lookback, target):
    """Support, resistance, and the levels below and above for a stop"""
    result = full((4, close.size), nan)
    ranges = nb_true_range(high, low, close)
    levels = full(4, nan)
    count = side = first = 0
    for i in range(lookback, close.size):
        new_side = int(sign(close[i - lookback] - close[i]))
        count = min(count + 1, target) if new_side == side else 1
        if new_side != side:
            first, side = i, new_side
        if side != 0 and count == target:
            k = first
            for j in range(first, i + 1):
                if (side > 0 and low[j] < low[k]) or (side < 0 and high[j] > high[k]):
                    k = j
            if side > 0:
                levels[1] = high[first:i + 1].max()
                levels[2] = low[k] - ranges[k]
            else:
                levels[0] = low[first:i + 1].min()
                levels[3] = high[k] + ranges[k]
        result[:, i] = levels
    return result
