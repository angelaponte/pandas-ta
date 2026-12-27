# -*- coding: utf-8 -*-
# Adapted from Wickra (MIT License), rewritten in Python with changes. See
# THIRD_PARTY_LICENSES.
"""Data of futures and perpetual swaps from the R community"""
from numpy import isnan, nan, where
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import v_lowerbound, v_pos_default
from pandas_ta.utils._arrays import (
    accumulate,
    deviation,
    divide,
    shift,
    sma,
    v_arrays
)
from pandas_ta.utils._result import finish

__all__ = [
    "basis",
    "funding",
    "leverage",
    "long_short",
    "oi_flow",
]


def basis(
    close: Series, spot: Series, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Basis

    The difference between the price of a future or a perpetual swap and the
    spot price or index, relative to it. It is also known as premium, and as
    calendar spread if both are futures.

    Sources:
        * [Investopedia](https://www.investopedia.com/terms/b/basis.asp)

    Parameters:
        close (pd.Series): ```close``` Series
        spot (pd.Series): The spot price, or the price of the nearer future
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. 0.01 means 1%
    """
    # Validate
    data = v_arrays(1, close, spot)
    if data is None:
        return

    # Calculate
    c, s = data

    # Offset, Fill, Name and Category
    return finish(
        divide(c - s, s), "BASIS", "derivatives", close.index, offset, kwargs
    )


def funding(
    rate: Series, length: Int = None, intervals: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Funding Rate

    The funding rate of a perpetual swap: per year, its average, and how
    unusual it is.

    Sources:
        * [Binance](https://www.binance.com/en/support/faq/360033525031)

    Parameters:
        rate (pd.Series): Funding rate per interval
        length (int): The period of the average and the standard deviation.
            Default: ```30```
        intervals (float): Intervals per year. The default is one every 8 hours.
            Default: ```1095```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns: Rate per year, average rate per interval,
            and Z-Score
    """
    # Validate
    length = v_lowerbound(length, 1, 30)
    intervals = v_pos_default(intervals, 1095)
    data = v_arrays(length, rate)
    if data is None:
        return

    # Calculate
    r = data[0]
    average = sma(r, length)
    zscore = divide(r - average, deviation(r, length), 0)

    # Offset, Fill, Name and Category
    data = {
        f"FUNDa_{intervals}": r * intervals,
        f"FUND_{length}": average,
        f"FUNDz_{length}": zscore
    }
    return finish(
        data, f"FUND_{length}_{intervals}", "derivatives", rate.index, offset,
        kwargs
    )


def leverage(
    open_interest: Series, reserves: Series, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Estimated Leverage Ratio

    The open interest of an exchange divided by the coins that it holds: how
    much leverage its traders use on average.

    Sources:
        * [CryptoQuant](https://userguide.cryptoquant.com/cryptoquant-metrics/market/estimated-leverage-ratio)

    Parameters:
        open_interest (pd.Series): Open interest
        reserves (pd.Series): Reserve of the exchange in the same unit
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    data = v_arrays(1, open_interest, reserves)
    if data is None:
        return

    # Calculate
    x_open_interest, x_reserves = data

    # Offset, Fill, Name and Category
    return finish(
        divide(x_open_interest, x_reserves), "ELR", "derivatives",
        open_interest.index, offset, kwargs
    )


def long_short(
    longs: Series, shorts: Series, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Long/Short Ratio

    Compares two sides: the size of all long and short positions, the volume of
    the buying and selling takers, or the long and short positions that were
    liquidated.

    Sources:
        * [Binance](https://www.binance.com/en/support/faq/360041543851)

    Parameters:
        longs (pd.Series): Size of the long positions, or volume of the buying
            takers
        shorts (pd.Series): Size of the short positions, or volume of the
            selling takers
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 4 columns: Ratio, difference, sum, and difference
            divided by the sum
    """
    # Validate
    data = v_arrays(1, longs, shorts)
    if data is None:
        return

    # Calculate
    x_longs, x_shorts = data
    net, both = x_longs - x_shorts, x_longs + x_shorts

    # Offset, Fill, Name and Category
    data = {
        "LSR": divide(x_longs, x_shorts),
        "LSnet": net,
        "LSsum": both,
        "LSimb": divide(net, both, 0)
    }
    return finish(data, "LSR", "derivatives", longs.index, offset, kwargs)


def oi_flow(
    close: Series, volume: Series, open_interest: Series, length: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Open Interest Analysis

    How the number of open contracts develops. If it grows faster than the
    price, new positions are opened. If it is large compared to the volume,
    positions are held for longer.

    Sources:
        * [CME Group](https://www.cmegroup.com/education/courses/introduction-to-futures/open-interest.html)

    Parameters:
        close (pd.Series): ```close``` Series
        volume (pd.Series): ```volume``` Series
        open_interest (pd.Series): Open interest
        length (int): The period. Default: ```20```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 5 columns: Change since the previous bar, change in
            percent within the period, the same minus the change of the price
            in percent, open interest divided by the volume, and the average
            price of all bars weighted by it
    """
    # Validate
    length = v_pos_default(length, 20)
    data = v_arrays(length+1, close, volume, open_interest)
    if data is None:
        return

    # Calculate
    c, v, x_open_interest = data
    x = x_open_interest
    momentum = 100 * divide(x - shift(x, length), shift(x, length))
    move = 100 * divide(c - shift(c, length), shift(c, length))
    weight = where(isnan(c), nan, x)
    average = divide(accumulate(c * x), accumulate(weight))

    # Offset, Fill, Name and Category
    data = {
        "OId": x - shift(x),
        f"OIm_{length}": momentum,
        f"OIdiv_{length}": momentum - move,
        "OIv": divide(x, v),
        "OIw": average
    }
    return finish(data, f"OI_{length}", "derivatives", close.index, offset, kwargs)
