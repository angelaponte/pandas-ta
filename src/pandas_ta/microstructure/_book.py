# -*- coding: utf-8 -*-
# Adapted from Wickra (MIT License), rewritten in Python with changes. See
# THIRD_PARTY_LICENSES.
"""Volume at all prices of trades and order books"""
from numpy import (
    array,
    bincount,
    cumsum,
    errstate,
    float64,
    inf,
    isfinite,
    nan,
    round,
    unique,
    where
)
from pandas import DataFrame, Index, Series
from pandas_ta._typing import Array, DictLike, Int, IntFloat
from pandas_ta.utils import v_pos_default
from pandas_ta.utils._arrays import divide, v_arrays
from pandas_ta.utils._result import finish

__all__ = [
    "depth_slope",
    "footprint",
]


def footprint(
    close: Series, volume: Series, side: Series, tick: IntFloat = None,
    **kwargs: DictLike
) -> DataFrame:
    """Footprint

    The volume at each price that sellers and buyers have started, for example
    of the trades of one bar.

    Sources:
        * [Investopedia](https://www.investopedia.com/terms/f/footprint-charts.asp)

    See Also:
        ```trade_side``` for an estimate of the side, and ```vp```

    Parameters:
        close (pd.Series): Price of the trades
        volume (pd.Series): Volume of the trades
        side (pd.Series): 1 for a buyer and -1 for a seller
        tick (float): Difference between two prices of the result. Default: 2%
            of the range of all prices

    Returns:
        (pd.DataFrame): A row for each price where something was traded, and 3
            columns: price, sell_volume and buy_volume
    """
    # Validate
    data = v_arrays(1, close, volume, side)
    if data is None:
        return
    valid = isfinite(sum(data))
    c, v, x = [y[valid] for y in data]
    if c.size == 0:
        return
    tick = float(v_pos_default(tick, (c.max() - c.min()) / 50 or abs(c[0])))
    if not 0 < tick < inf:
        return

    # Calculate
    # Only the prices of trades, so a small tick does not need more memory
    with errstate(over="ignore"):
        price = round(c / tick) * tick
    price, level = unique(where(isfinite(price), price, c), return_inverse=True)
    buy = bincount(level, where(x > 0, v, 0.0))
    sell = bincount(level, where(x > 0, 0.0, v))

    # Name and Category
    data = {
        "price": price,
        "sell_volume": sell,
        "buy_volume": buy
    }
    return finish(
        data, f"FOOTPRINT_{tick:g}", "microstructure", Index(range(price.size))
    )


def _slope(distance: Array, size: Array) -> Array:
    """Slope of the regression of the total size on the distance"""
    size = cumsum(size, axis=1)
    x = distance - distance.mean(axis=1, keepdims=True)
    y = size - size.mean(axis=1, keepdims=True)
    return divide((x * y).sum(axis=1), (x * x).sum(axis=1))


def depth_slope(
    bids: DataFrame, asks: DataFrame,
    bid_sizes: DataFrame, ask_sizes: DataFrame,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Depth Slope

    How fast the size of the orders grows with the distance from the middle of
    the best bid and ask. With a large slope, a large order moves the price
    less.

    Sources:
        * Randi Naes and Johannes A. Skjeltorp, "Order book characteristics and
          the volume-volatility relation", 2006

    Parameters:
        bids (pd.DataFrame): Prices of the bids, a column for each level with
            the best one first
        asks (pd.DataFrame): Prices of the asks, in the same way
        bid_sizes (pd.DataFrame): Sizes of the bids
        ask_sizes (pd.DataFrame): Sizes of the asks
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): Average of the slopes of both sides
    """
    # Validate
    frames = [bids, asks, bid_sizes, ask_sizes]
    if any(not isinstance(x, DataFrame) or x.shape[1] < 2 for x in frames):
        return
    if bids.shape != bid_sizes.shape or asks.shape != ask_sizes.shape \
        or len(bids) != len(asks):
        raise ValueError("Prices and sizes must have the same shape")
    b, a, bs, as_ = [array(x, dtype=float64) for x in frames]

    # Calculate
    middle = (b[:, :1] + a[:, :1]) / 2
    result = (_slope(middle - b, bs) + _slope(a - middle, as_)) / 2
    result = where(isfinite(result), result, nan)

    # Offset, Fill, Name and Category
    return finish(
        result, "DSLOPE", "microstructure", bids.index, offset, kwargs
    )
