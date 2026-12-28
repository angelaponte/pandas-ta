# -*- coding: utf-8 -*-
# Adapted from Wickra (MIT License), rewritten in Python with changes. See
# THIRD_PARTY_LICENSES.
"""Market breadth from the R community"""
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_bool, v_pos_default
from pandas_ta.utils._arrays import (
    accumulate,
    divide,
    ema,
    nb_ema,
    sma,
    v_arrays
)
from pandas_ta.utils._result import finish

__all__ = [
    "abi",
    "ad_line",
    "ad_ratio",
    "breadth_percent",
    "breadth_thrust",
    "hl_index",
    "mcclellan",
    "trin",
]


def abi(
    advances: Series, declines: Series, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Absolute Breadth Index

    The difference between the numbers of rising and falling assets, without
    its sign. It is large if most of the market moves in the same direction.

    Sources:
        * Norman G. Fosback, "Stock Market Logic", 1976

    See Also:
        ```breadth_counts``` to count them

    Parameters:
        advances (pd.Series): Number of rising assets
        declines (pd.Series): Number of falling assets
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    data = v_arrays(1, advances, declines)
    if data is None:
        return

    # Calculate
    a, d = data

    # Offset, Fill, Name and Category
    return finish(abs(a - d), "ABI", "breadth", advances.index, offset, kwargs)


def ad_line(
    advances: Series, declines: Series, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Advance-Decline Line

    The difference between the numbers of rising and falling assets, and its
    sum since the first bar. With their volumes instead, it is the
    Advance-Decline Volume Line, or Cumulative Volume Index. With new highs and
    new lows, it is the High-Low Line.

    Sources:
        * [StockCharts](https://chartschool.stockcharts.com/table-of-contents/market-indicators/advance-decline-line)

    See Also:
        ```breadth_counts``` to count them

    Parameters:
        advances (pd.Series): Number of rising assets, or their volume
        declines (pd.Series): Number of falling assets, or their volume
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: Difference, which is also known as TICK, and
            line
    """
    # Validate
    data = v_arrays(1, advances, declines)
    if data is None:
        return

    # Calculate
    a, d = data
    net = a - d

    # Offset, Fill, Name and Category
    data = {
        "ADNET": net,
        "ADL": accumulate(net)
    }
    return finish(data, "ADL", "breadth", advances.index, offset, kwargs)


def ad_ratio(
    advances: Series, declines: Series, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Advance-Decline Ratio

    The number of rising assets divided by the number of falling ones. With
    their volumes instead, it is the Up/Down Volume Ratio.

    Sources:
        * [Investopedia](https://www.investopedia.com/terms/a/advance-decline-ratio.asp)

    See Also:
        ```breadth_counts``` to count them

    Parameters:
        advances (pd.Series): Number of rising assets, or their volume
        declines (pd.Series): Number of falling assets, or their volume
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is empty if no assets fall
    """
    # Validate
    data = v_arrays(1, advances, declines)
    if data is None:
        return

    # Calculate
    a, d = data

    # Offset, Fill, Name and Category
    return finish(
        divide(a, d), "ADRATIO", "breadth", advances.index, offset, kwargs
    )


def breadth_percent(
    count: Series, total: Series, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Breadth Percent

    The part of all assets with a property. It is the Bullish Percent Index if
    they have a buy signal of a point and figure chart, or the percentage of
    the assets above their moving average.

    Sources:
        * [StockCharts](https://chartschool.stockcharts.com/table-of-contents/market-indicators/bullish-percent-index)

    See Also:
        ```breadth_counts``` to count them

    Parameters:
        count (pd.Series): Number of the assets with the property
        total (pd.Series): Number of all assets
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. From ```0``` to ```100```
    """
    # Validate
    data = v_arrays(1, count, total)
    if data is None:
        return

    # Calculate
    n, t = data

    # Offset, Fill, Name and Category
    return finish(
        100 * divide(n, t), "BPCT", "breadth", count.index, offset, kwargs
    )


def breadth_thrust(
    advances: Series, declines: Series, length: Int = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Zweig Breadth Thrust

    Martin Zweig's exponential average of the part of the assets that rise. It
    is a buy signal if it goes from below ```0.4``` to above ```0.615``` within
    10 days.

    Sources:
        * Martin E. Zweig, "Winning on Wall Street", 1986

    See Also:
        ```breadth_counts``` to count them

    Parameters:
        advances (pd.Series): Number of rising assets
        declines (pd.Series): Number of falling assets
        length (int): The period. Default: ```10```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 10)
    data = v_arrays(length, advances, declines)
    if data is None:
        return

    # Calculate
    a, d = data

    # Offset, Fill, Name and Category
    return finish(
        ema(divide(a, a + d), length), f"BTHRUST_{length}", "breadth",
        advances.index, offset, kwargs
    )


def hl_index(
    new_highs: Series, new_lows: Series, length: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """High-Low Index

    The average percentage of new highs among all new highs and new lows. More
    than ```50``` is a rising market.

    Sources:
        * [StockCharts](https://chartschool.stockcharts.com/table-of-contents/market-indicators/high-low-index)

    See Also:
        ```breadth_counts``` to count them

    Parameters:
        new_highs (pd.Series): Number of assets with a new high
        new_lows (pd.Series): Number of assets with a new low
        length (int): The period. Default: ```10```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column

    Note:
        A bar without any new high or low counts as 0, like in most charts.
    """
    # Validate
    length = v_pos_default(length, 10)
    data = v_arrays(length, new_highs, new_lows)
    if data is None:
        return

    # Calculate
    h, l = data

    # Offset, Fill, Name and Category
    return finish(
        sma(100 * divide(h, h + l, 0.5), length), f"HLI_{length}", "breadth",
        new_highs.index, offset, kwargs
    )


def mcclellan(
    advances: Series, declines: Series, fast: Int = None, slow: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """McClellan Oscillator and Summation Index

    Sherman and Marian McClellan's difference between a fast and a slow
    exponential average of the net advances, and its sum. The net advances are
    per 1000 assets, so that the number of assets does not matter.

    Sources:
        * Sherman and Marian McClellan, "Patterns for Profit", 1970

    See Also:
        ```breadth_counts``` to count them

    Parameters:
        advances (pd.Series): Number of rising assets
        declines (pd.Series): Number of falling assets
        fast (int): The period of the fast average. Default: ```19```
        slow (int): The period of the slow average. Default: ```39```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        presma (bool): Start both averages with the average of their first
            values, and not with the first value. Default: ```True```
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: Oscillator and Summation Index
    """
    # Validate
    fast = v_pos_default(fast, 19)
    slow = v_pos_default(slow, 39)
    data = v_arrays(1, advances, declines)
    if data is None:
        return

    # Calculate
    a, d = data
    fast, slow = min(fast, slow), max(fast, slow)
    net = 1000 * divide(a - d, a + d, 0)
    presma = v_bool(kwargs.get("presma"), True)
    result = nb_ema(net, fast if presma else 1, 2 / (fast + 1)) \
        - nb_ema(net, slow if presma else 1, 2 / (slow + 1))

    # Offset, Fill, Name and Category
    data = {
        f"MCO_{fast}_{slow}": result,
        f"MCSI_{fast}_{slow}": accumulate(result)
    }
    return finish(
        data, f"MCO_{fast}_{slow}", "breadth", advances.index, offset, kwargs
    )


def trin(
    advances: Series, declines: Series, up_volume: Series, down_volume: Series,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Arms Index (TRIN)

    Richard Arms' ratio of the number of rising and falling assets, divided by
    the ratio of their volumes. Less than ```1``` means that the rising assets
    have more volume than their number lets expect.

    Sources:
        * Richard W. Arms, "The Arms Index (TRIN)", 1989

    See Also:
        ```breadth_counts``` to count them

    Parameters:
        advances (pd.Series): Number of rising assets
        declines (pd.Series): Number of falling assets
        up_volume (pd.Series): Volume of the rising assets
        down_volume (pd.Series): Volume of the falling assets
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is empty if no assets fall, or none with a
            volume rise
    """
    # Validate
    data = v_arrays(1, advances, declines, up_volume, down_volume)
    if data is None:
        return

    # Calculate
    a, d, x_up_volume, x_down_volume = data

    # Offset, Fill, Name and Category
    return finish(
        divide(a, d) * divide(x_down_volume, x_up_volume), "TRIN", "breadth",
        advances.index, offset, kwargs
    )
