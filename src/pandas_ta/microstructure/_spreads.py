# -*- coding: utf-8 -*-
# Adapted from bidask (MIT License), rewritten in Python with changes. See
# THIRD_PARTY_LICENSES.
"""Bid-ask spreads estimated from the prices of bars"""
from numpy import exp, isnan, log, maximum, minimum, nan, sign, sqrt, where
from pandas import DataFrame, Series
from pandas_ta._typing import Array, DictLike, Int, List, Tuple
from pandas_ta.utils import v_bool, v_lowerbound
from pandas_ta.utils._arrays import divide, shift, sma, v_arrays
from pandas_ta.utils._result import finish

__all__ = [
    "ar_spread",
    "cs_spread",
    "edge",
    "ohlc_spread",
    "roll_spread",
]


def ar_spread(
    high: Series, low: Series, close: Series, length: Int = None,
    signed: bool = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Abdi-Ranaldo Spread

    Farshid Abdi and Angelo Ranaldo's estimate of the difference between the
    bid and the ask, from the distance of the close from the middle of its bar
    and of the next one.

    Sources:
        * Farshid Abdi and Angelo Ranaldo, "A Simple Estimation of Bid-Ask
          Spreads from Daily Close, High, and Low Prices", 2017

    See Also:
        ```edge```, which is more precise

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        signed (bool): If True, an estimate below zero has its sign. Default:
            ```False```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: Spread of the whole period, and average of
            the ones of two bars. 0.01 means 1%
    """
    # Validate
    length = v_lowerbound(length, 2, 20)
    signed = v_bool(signed, False)
    data = v_arrays(length, high, low, close)
    if data is None:
        return

    # Calculate
    h, l, c = data
    h, l, c = _logs(h, l, c)
    middle, c1 = (h + l) / 2, shift(c)
    squares = 4 * (c1 - shift(middle)) * (c1 - middle)
    result = _root(sma(squares, length - 1), signed)
    single = sma(sqrt(maximum(squares, 0)), length - 1)

    # Offset, Fill, Name and Category
    data = {
        f"AR_{length}": result,
        f"AR2_{length}": single
    }
    return finish(
        data, f"AR_{length}", "microstructure", high.index, offset, kwargs
    )


def _logs(*prices: Array) -> List[Array]:
    return [log(where(x > 0, x, nan)) for x in prices]


def _root(squares: Array, signed: bool) -> Array:
    root = sqrt(abs(squares))
    return sign(squares) * root if signed else root


def cs_spread(
    high: Series, low: Series, close: Series, length: Int = None,
    signed: bool = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Corwin-Schultz Spread

    Shane Corwin and Paul Schultz's estimate of the difference between the bid
    and the ask, from the ranges of one and of two bars: the part of the range
    that comes from the volatility grows with the time, and the one from the
    spread does not.

    Sources:
        * Shane A. Corwin and Paul Schultz, "A Simple Way to Estimate
          Bid-Ask Spreads from Daily High and Low Prices", 2012

    See Also:
        ```edge```, which is more precise

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        signed (bool): If True, an estimate below zero has its sign. Default:
            ```False```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: Average of the spreads, and average with the
            ones below zero as zero. 0.01 means 1%
    """
    # Validate
    length = v_lowerbound(length, 2, 20)
    signed = v_bool(signed, False)
    data = v_arrays(length, high, low, close)
    if data is None:
        return

    # Calculate
    h, l, c = data
    h, l, c = _logs(h, l, c)
    h1, l1, c1 = shift(h), shift(l), shift(c)
    gap = maximum(0, c1 - h) + minimum(0, c1 - l)
    single = (h - l) ** 2 + (h1 - l1) ** 2
    double = (maximum(h + gap, h1) - minimum(l + gap, l1)) ** 2
    k = 3 - 2 * sqrt(2)
    alpha = (sqrt(2 * single) - sqrt(single)) / k - sqrt(double / k)
    spread = 2 * (exp(alpha) - 1) / (1 + exp(alpha))
    result = sma(spread, length - 1)
    result = result if signed else abs(result)

    # Offset, Fill, Name and Category
    data = {
        f"CS_{length}": result,
        f"CS2_{length}": sma(maximum(spread, 0), length - 1)
    }
    return finish(
        data, f"CS_{length}", "microstructure", high.index, offset, kwargs
    )


def edge(
    open_: Series, high: Series, low: Series, close: Series,
    length: Int = None, signed: bool = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """EDGE Spread

    David Ardia, Emanuele Guidotti and Tim Kroencke's efficient estimate of the
    difference between the bid and the ask from the prices of bars. It combines
    four estimates by their variances, and it is also correct if there are few
    trades per bar.

    Sources:
        * David Ardia, Emanuele Guidotti, Tim A. Kroencke, "Efficient
          estimation of bid-ask spreads from open, high, low, and close
          prices", 2024
        * [bidask](https://github.com/eguidotti/bidask)

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        signed (bool): If True, an estimate below zero has its sign. Default:
            ```False```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. 0.01 means 1%
    """
    # Validate
    length = v_lowerbound(length, 2, 20)
    signed = v_bool(signed, False)
    data = v_arrays(length, open_, high, low, close)
    if data is None:
        return

    # Calculate
    o, h, l, c = data
    o, h, l, c = _logs(o, h, l, c)
    n = length - 1
    middle, c1 = (h + l) / 2, shift(c)
    h1, l1, middle1 = shift(h), shift(l), shift(middle)
    r1, r2, r3 = middle - o, o - middle1, middle - c1
    r4, r5 = c1 - middle1, o - c1
    r1 = where(isnan(r2), nan, r1)
    moves, opens, closes = _trades(o, h, l, c1, h1, l1)

    pt, po, pc = sma(moves, n), sma(opens, n), sma(closes, n)
    few = ~((pt * n > 1.5) & (po > 0) & (pc > 0))
    pt, po, pc = [where(few, nan, x) for x in (pt, po, pc)]
    a1, a2 = -4 / po, -4 / pc
    a3, a4, a5, a6 = [
        sma(x, n) / pt for x in (r1, moves * r4, r3, r5)
    ]
    r12, r34, r15, r45 = r1 * r2, r3 * r4, r1 * r5, r4 * r5
    t2, t4, t5 = moves * r2, moves * r4, moves * r5

    e1 = a1 * (sma(r12, n) - a3 * sma(t2, n)) \
        + a2 * (sma(r34, n) - a4 * sma(r3, n))
    e2 = a1 * (sma(r15, n) - a3 * sma(t5, n)) \
        + a2 * (sma(r45, n) - a4 * sma(r5, n))
    v1 = a1 ** 2 * (
        sma(r12 ** 2, n) - 2 * a3 * sma(t2 * r12, n)
        + a3 ** 2 * sma(t2 * r2, n)
    ) + a2 ** 2 * (
        sma(r34 ** 2, n) - 2 * a5 * sma(t4 * r34, n)
        + a5 ** 2 * sma(t4 * r4, n)
    ) + 2 * a1 * a2 * (
        sma(r12 * r34, n) - a3 * sma(t2 * r34, n)
        - a5 * sma(t4 * r12, n) + a3 * a5 * sma(t2 * r4, n)
    ) - e1 ** 2
    v2 = a1 ** 2 * (
        sma(r15 ** 2, n) - 2 * a3 * sma(t5 * r15, n)
        + a3 ** 2 * sma(t5 * r5, n)
    ) + a2 ** 2 * (
        sma(r45 ** 2, n) - 2 * a6 * sma(t4 * r45, n)
        + a6 ** 2 * sma(t4 * r4, n)
    ) + 2 * a1 * a2 * (
        sma(r15 * r45, n) - a3 * sma(t5 * r45, n)
        - a6 * sma(moves * r1 * r45, n) + a3 * a6 * sma(t4 * r5, n)
    ) - e2 ** 2
    both = v1 + v2
    squares = where(
        both > 0, divide(v2 * e1 + v1 * e2, both), (e1 + e2) / 2
    )

    # Offset, Fill, Name and Category
    return finish(
        _root(squares, signed), f"EDGE_{length}", "microstructure",
        open_.index, offset, kwargs
    )


def _trades(
    o: Array, h: Array, l: Array, c1: Array, h1: Array, l1: Array
) -> Tuple[Array, Array, Array]:
    """If there was a trade at another price, and if the open and the previous
    close are not the high and the low. Differences that are only rounding do
    not count."""
    def other(x, y):
        return 1.0 * (abs(x - y) > 1e-9)

    missing = isnan(h + l + c1)
    moves = where(missing, nan, maximum(other(h, l), other(l, c1)))
    opens = moves * (other(o, h) + other(o, l))
    closes = moves * (other(c1, h1) + other(c1, l1))
    opens = where(isnan(o), nan, opens)
    return moves, opens, closes


def ohlc_spread(
    open_: Series, high: Series, low: Series, close: Series,
    length: Int = None, signed: bool = None, offset: Int = None,
    **kwargs: DictLike
) -> DataFrame:
    """OHLC Spreads

    The four single estimates of the difference between the bid and the ask
    that ```edge``` combines. Each uses the prices in its name: Close, High,
    Low and Open.

    Sources:
        * David Ardia, Emanuele Guidotti, Tim A. Kroencke, "Efficient
          estimation of bid-ask spreads from open, high, low, and close
          prices", 2024

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        signed (bool): If True, an estimate below zero has its sign. Default:
            ```False```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 4 columns: OHL, OHLC, CHL and CHLO. 0.01 means 1%
    """
    # Validate
    length = v_lowerbound(length, 2, 20)
    signed = v_bool(signed, False)
    data = v_arrays(length, open_, high, low, close)
    if data is None:
        return

    # Calculate
    o, h, l, c = data
    o, h, l, c = _logs(o, h, l, c)
    n = length - 1
    middle, c1 = (h + l) / 2, shift(c)
    middle1 = shift(middle)
    moves, opens, closes = _trades(o, h, l, c1, shift(h), shift(l))
    pt, po, pc = sma(moves, n), sma(opens, n), sma(closes, n)
    part_moves = where(pt > 0, pt, nan)

    def spread(a, b, part):
        a, b = where(isnan(b), nan, a), where(isnan(a), nan, b)
        product = sma(a * b, n) - sma(a, n) * sma(moves * b, n) / part_moves
        valid = (pt * n > 1.5) & (part > 0)
        return _root(-8 / where(valid, part, nan) * product, signed)

    # Offset, Fill, Name and Category
    data = {
        f"SPREADohl_{length}": spread(middle - o, o - middle1, po),
        f"SPREADohlc_{length}": spread(middle - o, o - c1, po),
        f"SPREADchl_{length}": spread(middle - c1, c1 - middle1, pc),
        f"SPREADchlo_{length}": spread(o - c1, c1 - middle1, pc)
    }
    return finish(
        data, f"SPREAD_{length}", "microstructure", open_.index, offset, kwargs
    )


def roll_spread(
    close: Series, length: Int = None, signed: bool = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Roll Spread

    Richard Roll's estimate of the difference between the bid and the ask: if
    trades change between both, a change of the price tends to be followed by
    the opposite one.

    Sources:
        * Richard Roll, "A Simple Implicit Measure of the Effective Bid-Ask
          Spread in an Efficient Market", 1984

    See Also:
        ```edge```, which is more precise

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        signed (bool): If True, it has its sign. It is below zero if the price
            has a trend, and then there is no estimate of the spread. Default:
            ```False```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. 0.01 means 1%
    """
    # Validate
    length = v_lowerbound(length, 3, 20)
    signed = v_bool(signed, False)
    data = v_arrays(length, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    c = _logs(c)[0]
    n = length - 2
    now = c - shift(c)
    last = where(isnan(now), nan, shift(now))
    now = where(isnan(last), nan, now)
    product = sma(now * last, n) - sma(now, n) * sma(last, n)

    # Offset, Fill, Name and Category
    return finish(
        _root(-4 * n / (n - 1) * product, signed), f"ROLL_{length}",
        "microstructure", close.index, offset, kwargs
    )
