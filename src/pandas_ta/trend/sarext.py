# -*- coding: utf-8 -*-
from numpy import full, isnan, nan
from numba import njit
from pandas import Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import v_offset, v_pos_default, v_scalar, v_series
from pandas_ta.utils._windows import v_sizes



@njit(cache=True)
def nb_sarext(
    high, low, startvalue, offsetonreverse,
    af0_long, af_long, max_af_long, af0_short, af_short, max_af_short
):
    m = high.size
    result = full(m, nan)

    first = 0
    while first < m and (isnan(high[first]) or isnan(low[first])):
        first += 1
    if first + 1 >= m:
        return result

    if startvalue == 0:
        down = low[first] - low[first + 1]
        falling = down > 0 and down > high[first + 1] - high[first]
        sar = high[first] if falling else low[first]
    else:
        falling = startvalue < 0
        sar = abs(startvalue)
    ep = low[first + 1] if falling else high[first + 1]
    af = af0_short if falling else af0_long
    highest, lowest = high[first + 1], low[first + 1]

    for i in range(first + 1, m):
        if isnan(high[i]) or isnan(low[i]):
            continue
        highest, lowest = max(highest, high[i]), min(lowest, low[i])

        if (high[i] >= sar) if falling else (low[i] <= sar):
            # Reverse to the extreme price of the last position
            falling = not falling
            if falling:
                sar = max(ep, highest) * (1 + offsetonreverse)
                ep, af = low[i], af0_short
            else:
                sar = min(ep, lowest) * (1 - offsetonreverse)
                ep, af = high[i], af0_long
        elif falling and low[i] < ep:
            ep, af = low[i], min(af + af_short, max_af_short)
        elif not falling and high[i] > ep:
            ep, af = high[i], min(af + af_long, max_af_long)

        result[i] = -sar if falling else sar

        # The next value is not inside of the last two bars
        sar += af * (ep - sar)
        sar = max(sar, highest) if falling else min(sar, lowest)
        highest, lowest = high[i], low[i]
    return result


def sarext(
    high: Series, low: Series,
    startvalue: IntFloat = None, offsetonreverse: IntFloat = None,
    af0_long: IntFloat = None, af_long: IntFloat = None,
    max_af_long: IntFloat = None, af0_short: IntFloat = None,
    af_short: IntFloat = None, max_af_short: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Parabolic SAR - Extended

    The ```psar``` with separate settings for long and short positions. The values
    of short positions are negative.

    Sources:
        * J. Welles Wilder's "New Concepts in Technical Trading Systems" Book
        * [TA Lib](https://ta-lib.org)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        startvalue (float): Initial value. A positive value starts long and
            a negative value starts short. ```0``` starts in the direction
            of the second bar. Default: ```0```
        offsetonreverse (float): Fraction added to the first value of a
            short position, and subtracted from that of a long position.
            Default: ```0```
        af0_long (float): Initial acceleration factor of long positions.
            Default: ```0.02```
        af_long (float): Increase of the factor of long positions. Default:
            ```0.02```
        max_af_long (float): Largest factor of long positions. Default:
            ```0.2```
        af0_short (float): Initial acceleration factor of short positions.
            Default: ```0.02```
        af_short (float): Increase of the factor of short positions.
            Default: ```0.02```
        max_af_short (float): Largest factor of short positions. Default:
            ```0.2```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    high = v_series(high, 2)
    low = v_series(low, 2)

    if high is None or low is None:
        return

    startvalue = v_scalar(startvalue, 0)
    offsetonreverse = v_pos_default(offsetonreverse, 0.0)
    max_af_long = v_pos_default(max_af_long, 0.2)
    af0_long = min(v_pos_default(af0_long, 0.02), max_af_long)
    af_long = min(v_pos_default(af_long, 0.02), max_af_long)
    max_af_short = v_pos_default(max_af_short, 0.2)
    af0_short = min(v_pos_default(af0_short, 0.02), max_af_short)
    af_short = min(v_pos_default(af_short, 0.02), max_af_short)
    offset = v_offset(offset)

    # Calculate
    np_high, np_low = high.to_numpy(), low.to_numpy()
    v_sizes(np_high, np_low)
    result = nb_sarext(
        np_high, np_low, startvalue, offsetonreverse,
        af0_long, af_long, max_af_long, af0_short, af_short, max_af_short
    )
    sarext = Series(result, index=high.index)

    # Offset
    if offset != 0:
        sarext = sarext.shift(offset)

    # Fill
    if "fillna" in kwargs:
        sarext.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    sarext.name = "SAREXT"
    sarext.category = "trend"

    return sarext
