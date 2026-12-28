# -*- coding: utf-8 -*-
# Adapted from Wickra (MIT License), rewritten in Python with changes. See
# THIRD_PARTY_LICENSES.
"""Trades, quotes and order books from the R community"""
from numba import njit
from numpy import empty, full, isnan, log, nan, sign, sqrt, where, zeros
from pandas import DataFrame, Series
from pandas_ta._typing import Array, DictLike, Int, IntFloat
from pandas_ta.utils import v_lowerbound, v_pos_default
from pandas_ta.utils._arrays import (
    accumulate,
    divide,
    shift,
    sma,
    total,
    v_arrays
)
from pandas_ta.utils._pivots import on_valid
from pandas_ta.utils._result import finish
from pandas_ta.utils._windows import (
    nb_cross_products,
    nb_eliminate,
    nb_rolling_products,
    nb_rolling_sum
)

__all__ = [
    "amihud",
    "book_imbalance",
    "cvd",
    "info_share",
    "kyle",
    "microprice",
    "ofi",
    "trade_imbalance",
    "trade_side",
    "trade_signs",
    "trade_spread",
    "vpin",
]


def amihud(
    close: Series, volume: Series, length: Int = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Amihud Illiquidity

    How much the price moves per traded value: the average of the size of the
    log return divided by the turnover. The larger it is, the less liquid is
    the asset.

    Sources:
        * Yakov Amihud, "Illiquidity and stock returns: cross-section and
          time-series effects", 2002

    Parameters:
        close (pd.Series): ```close``` Series
        volume (pd.Series): ```volume``` Series
        length (int): The period. Default: ```20```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is per million of the currency. Bars without
            volume or price are skipped
    """
    # Validate
    length = v_pos_default(length, 20)
    data = v_arrays(length+1, close, volume)
    if data is None:
        return

    # Calculate
    c, v = data
    traded = c * v > 0
    price, size = where(traded, c, nan), where(traded, v, nan)
    result = on_valid(_illiquidity, price, size, args=(length,))

    # Offset, Fill, Name and Category
    return finish(
        1_000_000 * result, f"AMIHUD_{length}", "microstructure", close.index,
        offset, kwargs
    )


def _illiquidity(price: Array, size: Array, n: Int) -> Array:
    move = abs(log(price / shift(price)))
    return sma(divide(move, price * size), n)


def book_imbalance(
    bid_size: Series, ask_size: Series, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Order Book Imbalance

    If there are more orders to buy or to sell, from ```-1``` to ```1```.

    Sources:
        * Rama Cont, Arseniy Kukanov, Sasha Stoikov, "The Price Impact of
          Order Book Events", 2014

    Parameters:
        bid_size (pd.Series): Size of the best bid, or the sum of some or all
            levels
        ask_size (pd.Series): Size of the best ask, or the sum of as many
            levels
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    data = v_arrays(1, bid_size, ask_size)
    if data is None:
        return

    # Calculate
    x_bid_size, x_ask_size = data

    # Offset, Fill, Name and Category
    return finish(
        divide(x_bid_size - x_ask_size, x_bid_size + x_ask_size, 0), "OBI",
        "microstructure", bid_size.index, offset, kwargs
    )


def cvd(
    volume: Series, side: Series, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Cumulative Volume Delta

    The volume of the trades with the sign of the side that started them, and
    its sum since the first one.

    Sources:
        * [Investopedia](https://www.investopedia.com/terms/v/volume-analysis.asp)

    Parameters:
        volume (pd.Series): ```volume``` Series
        side (pd.Series): 1 for a buyer and -1 for a seller. See
            ```trade_side``` for an estimate
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: Signed volume and its sum
    """
    # Validate
    data = v_arrays(1, volume, side)
    if data is None:
        return

    # Calculate
    v, x_side = data
    signed = v * sign(x_side)

    # Offset, Fill, Name and Category
    data = {
        "SVOL": signed,
        "CVD": accumulate(signed)
    }
    return finish(data, "CVD", "microstructure", volume.index, offset, kwargs)


def info_share(
    close: Series, benchmark: Series, length: Int = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Hasbrouck Information Share

    If two prices of the same asset, for example of two exchanges, belong
    together, the part of the new information that arrives at the first one:
    ```1``` if it leads and ```0``` if it follows. It is the middle of
    Hasbrouck's bounds, for a model with one lag.

    Sources:
        * Joel Hasbrouck, "One Security, Many Markets: Determining the
          Contributions to Price Discovery", 1995

    Parameters:
        close (pd.Series): ```close``` Series
        benchmark (pd.Series): Price of the same asset at the other exchange
        length (int): The period. Default: ```60```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_lowerbound(length, 5, 60)
    data = v_arrays(length+2, close, benchmark)
    if data is None:
        return

    # Calculate
    c, b = data
    result = nb_info_share(c, b, length)

    # Offset, Fill, Name and Category
    return finish(
        result, f"INFOS_{length}", "microstructure", close.index, offset,
        kwargs
    )


@njit(cache=True, error_model="numpy")
def nb_info_share(x, y, n):
    m = x.size
    result, size, squares = full(m, nan), empty(5), empty((5, m - 2))
    # The last changes and difference, and the changes that they explain
    columns = empty((5, m - 2))
    columns[0], columns[1] = x[1:-1] - x[:-2], y[1:-1] - y[:-2]
    columns[2] = x[1:-1] - y[1:-1]
    columns[3], columns[4] = x[2:] - x[1:-1], y[2:] - y[1:-1]
    # Including the average: if all changes are equal, the differences from it
    # are only rounding errors
    for i in range(5):
        squares[i] = nb_rolling_sum(columns[i] ** 2, n)
    windows = empty((n, 5, 5))
    for end in range(n - 1, m - 2):
        k = end % n
        if k == 0 or end == n - 1:
            nb_cross_products(columns, n, end - k, windows)
        a = windows[k]
        size[:] = squares[:, end]
        if not nb_eliminate(a, size, 0, 3):
            continue
        if min(a[3, 3] / size[3], a[4, 4] / size[4]) <= 1e-10:
            continue  # Only rounding errors are left
        p, q = a[2, 4] / a[2, 2], -a[2, 3] / a[2, 2]
        xx, xy, yy = a[3, 3] / n, a[3, 4] / n, a[4, 4] / n
        total = p * p * xx + 2 * p * q * xy + q * q * yy
        if total > 0 and xx > 0 and yy > 0:
            upper = (p * sqrt(xx) + q * xy / sqrt(xx)) ** 2 / total
            lower = 1 - (q * sqrt(yy) + p * xy / sqrt(yy)) ** 2 / total
            result[end + 2] = (
                min(max(upper, 0.0), 1.0) + min(max(lower, 0.0), 1.0)
            ) / 2
    return result


def kyle(
    close: Series, volume: Series, side: Series, length: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Kyle's Lambda

    How much the price moves per unit of volume of the side that starts the
    trades: the slope of the regression of its changes on the signed volume.

    Sources:
        * Albert S. Kyle, "Continuous Auctions and Insider Trading", 1985

    Parameters:
        close (pd.Series): Price, best the middle of the bid and the ask
        volume (pd.Series): ```volume``` Series
        side (pd.Series): 1 for a buyer and -1 for a seller. See
            ```trade_side``` for an estimate
        length (int): The period. Default: ```20```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is empty if the signed volume is always the
            same
    """
    # Validate
    length = v_lowerbound(length, 1, 20)
    data = v_arrays(length+1, close, volume, side)
    if data is None:
        return

    # Calculate
    c, v, x_side = data
    move, signed = c - shift(c), v * sign(x_side)
    missing = isnan(move + signed)
    move, signed = where(missing, nan, move), where(missing, nan, signed)
    covariance = nb_rolling_products(move, signed, length)
    variance = nb_rolling_products(signed, signed, length)

    # Offset, Fill, Name and Category
    return finish(
        divide(covariance, variance), f"KYLE_{length}",
        "microstructure", close.index, offset, kwargs
    )


def microprice(
    bid: Series, ask: Series, bid_size: Series, ask_size: Series,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Microprice

    The middle of the bid and the ask, weighted by their sizes. It is nearer to
    the side with less orders, because the price will probably move there. And
    the quoted spread.

    Sources:
        * Sasha Stoikov, "The micro-price: a high-frequency estimator of
          future prices", 2018

    Parameters:
        bid (pd.Series): Best bid
        ask (pd.Series): Best ask
        bid_size (pd.Series): Size of the best bid
        ask_size (pd.Series): Size of the best ask
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: Microprice, and spread in basis points of
            the middle
    """
    # Validate
    data = v_arrays(1, bid, ask, bid_size, ask_size)
    if data is None:
        return

    # Calculate
    x_bid, x_ask, x_bid_size, x_ask_size = data
    both, middle = x_bid_size + x_ask_size, (x_bid + x_ask) / 2
    price = divide(x_bid * x_ask_size + x_ask * x_bid_size, both)
    price = where(both == 0, middle, price)

    # Offset, Fill, Name and Category
    data = {
        "MICRO": price,
        "QSPREAD": 10_000 * divide(x_ask - x_bid, middle)
    }
    return finish(data, "MICRO", "microstructure", bid.index, offset, kwargs)


def ofi(
    bid: Series, ask: Series, bid_size: Series, ask_size: Series,
    length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Order Flow Imbalance

    The sum of all changes of the best bid and ask that show more demand, minus
    the ones that show more supply.

    Sources:
        * Rama Cont, Arseniy Kukanov, Sasha Stoikov, "The Price Impact of
          Order Book Events", 2014

    Parameters:
        bid (pd.Series): Best bid
        ask (pd.Series): Best ask
        bid_size (pd.Series): Size of the best bid
        ask_size (pd.Series): Size of the best ask
        length (int): The period. Default: ```20```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 20)
    data = v_arrays(length+1, bid, ask, bid_size, ask_size)
    if data is None:
        return

    # Calculate
    x_bid, x_ask, x_bid_size, x_ask_size = data
    buy, sell = x_bid_size, x_ask_size
    up, down = x_bid - shift(x_bid), x_ask - shift(x_ask)
    demand = (up >= 0) * buy - (up <= 0) * shift(buy)
    supply = (down <= 0) * sell - (down >= 0) * shift(sell)
    flow = where(isnan(up + down), nan, demand - supply)

    # Offset, Fill, Name and Category
    return finish(
        total(flow, length), f"OFI_{length}", "microstructure", bid.index,
        offset, kwargs
    )


def trade_imbalance(
    volume: Series, side: Series, length: Int = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Trade Imbalance

    The volume of the trades that were started by buyers minus the one by
    sellers, divided by both, from ```-1``` to ```1```.

    Sources:
        * Tarun Chordia, Richard Roll, Avanidhar Subrahmanyam, "Order
          imbalance, liquidity, and market returns", 2002

    Parameters:
        volume (pd.Series): ```volume``` Series
        side (pd.Series): 1 for a buyer and -1 for a seller. See
            ```trade_side``` for an estimate
        length (int): The period. Default: ```20```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 20)
    data = v_arrays(length, volume, side)
    if data is None:
        return

    # Calculate
    v, x_side = data
    traded = where(isnan(x_side), nan, v)

    # Offset, Fill, Name and Category
    return finish(
        divide(total(v * sign(x_side), length), total(traded, length), 0),
        f"TIMB_{length}", "microstructure", volume.index, offset, kwargs
    )


def trade_side(
    close: Series, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Tick Rule

    Estimates who started a trade if it is not known: a buyer (```1```) if the
    last change of the price was up, and a seller (```-1```) if it was down.

    Sources:
        * Charles M. C. Lee and Mark J. Ready, "Inferring Trade Direction
          from Intraday Data", 1991

    Parameters:
        close (pd.Series): ```close``` Series
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is empty until the first change
    """
    # Validate
    data = v_arrays(1, close)
    if data is None:
        return

    # Calculate
    c = data[0]

    # Offset, Fill, Name and Category
    return finish(
        nb_last_sign(c), "SIDE", "microstructure", close.index, offset, kwargs
    )


@njit(cache=True)
def nb_last_sign(x):
    result = full(x.size, nan)
    last, side = nan, nan
    for i in range(x.size):
        if isnan(x[i]):
            continue
        if x[i] != last and not isnan(last):
            side = 1.0 if x[i] > last else -1.0
        last, result[i] = x[i], side
    return result


def trade_signs(
    side: Series, length: Int = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Probability of Informed Trading and Trade Sign Autocorrelation

    How one-sided the trades are, which is a simple estimate of the probability
    that somebody knows more than the market, and if a buyer tends to follow a
    buyer.

    Sources:
        * David Easley, Nicholas M. Kiefer, Maureen O'Hara, Joseph B.
          Paperman, "Liquidity, Information, and Infrequently Traded
          Stocks", 1996

    Parameters:
        side (pd.Series): 1 for a buyer and -1 for a seller. See
            ```trade_side``` for an estimate
        length (int): The period. Default: ```20```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: Probability from ```0``` to ```1```, and
            autocorrelation from ```-1``` to ```1```
    """
    # Validate
    length = v_lowerbound(length, 1, 20)
    data = v_arrays(length, side)
    if data is None:
        return

    # Calculate
    x_side = data[0]
    x = sign(x_side)

    # Offset, Fill, Name and Category
    data = {
        f"PIN_{length}": abs(sma(x, length)),
        f"TSAC_{length}": sma(x * shift(x), length - 1)
    }
    return finish(
        data, f"PIN_{length}", "microstructure", side.index, offset, kwargs
    )


def trade_spread(
    close: Series, side: Series, mid: Series, horizon: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Effective and Realized Spread

    What a trade costs: twice the distance of its price from the middle of the
    bid and the ask, and from the middle some trades later, when the market
    knows more.

    Sources:
        * Roger D. Huang and Hans R. Stoll, "Dealer versus auction markets:
          A paired comparison of execution costs on NASDAQ and the NYSE",
          1996

    Parameters:
        close (pd.Series): Price of the trades
        side (pd.Series): 1 for a buyer and -1 for a seller. See
            ```trade_side``` for an estimate
        mid (pd.Series): Middle of the bid and the ask at the trade
        horizon (int): Number of trades until the realized spread. Default:
            ```20```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: Effective spread, and realized spread of the
            trade ```horizon``` trades ago, so that no later ones are used.
            Both are in basis points
    """
    # Validate
    horizon = v_pos_default(horizon, 20)
    data = v_arrays(1, close, side, mid)
    if data is None:
        return

    # Calculate
    c, x_side, x_mid = data
    scale = 20_000 * divide(sign(x_side), x_mid)
    effective = scale * (c - x_mid)
    realized = shift(scale, horizon) * (shift(c, horizon) - x_mid)

    # Offset, Fill, Name and Category
    data = {
        "ESPREAD": effective,
        f"RSPREAD_{horizon}": realized
    }
    return finish(
        data, f"TSPREAD_{horizon}", "microstructure", close.index, offset,
        kwargs
    )


def vpin(
    volume: Series, side: Series, length: Int = None, bucket: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Volume-Synchronized Probability of Informed Trading

    The average imbalance between buyers and sellers in the last buckets, that
    all have the same volume. So it is calculated faster when more is traded.

    Sources:
        * David Easley, Marcos M. Lopez de Prado, Maureen O'Hara, "Flow
          Toxicity and Liquidity in a High-frequency World", 2012

    Parameters:
        volume (pd.Series): ```volume``` Series
        side (pd.Series): 1 for a buyer and -1 for a seller. See
            ```trade_side``` for an estimate
        length (int): Number of buckets. Default: ```50```
        bucket (float): Volume of a bucket. If it is 0, the average volume of
            the first ```length``` bars, or trades. Default: ```0.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. From ```0``` to ```1```
    """
    # Validate
    length = v_pos_default(length, 50)
    bucket = v_pos_default(bucket, 0.0)
    data = v_arrays(1, volume, side)
    if data is None:
        return

    # Calculate
    v, x_side = data
    traded = v[(v > 0) & ~isnan(x_side)]
    if traded.size < length:
        return
    size = bucket or traded[:length].mean()
    result = nb_vpin(v, x_side, size, length)
    result[:0 if bucket else (v > 0).cumsum().searchsorted(length)] = nan

    # Offset, Fill, Name and Category
    return finish(
        result, f"VPIN_{length}_{bucket}", "microstructure", volume.index,
        offset, kwargs
    )


@njit(cache=True)
def nb_vpin(volume, side, size, n):
    result = full(volume.size, nan)
    imbalances = zeros(n)
    count, total, signed = 0, 0.0, 0.0
    for i in range(volume.size):
        if isnan(volume[i]) or isnan(side[i]):
            continue
        direction, rest = sign(side[i]), max(volume[i], 0.0)
        if rest / size > n + 1:  # Fills all of the last buckets
            total += rest % size
            if total >= size * (1 - 1e-12):
                total = max(total - size, 0.0)
            imbalances[:] = abs(direction) * size
            count, signed, rest = count + n, direction * total, 0.0
        while rest > 0:
            part = min(rest, size - total)
            total, rest = total + part, rest - part
            signed += direction * part
            if total >= size * (1 - 1e-12):
                imbalances[count % n] = abs(signed)
                count, total, signed = count + 1, 0.0, 0.0
        if count >= n:
            result[i] = imbalances.sum() / (n * size)
    return result
