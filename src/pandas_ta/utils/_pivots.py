# -*- coding: utf-8 -*-
# Adapted from Wickra (MIT License), rewritten in Python with changes. See
# THIRD_PARTY_LICENSES.
"""Swing highs and lows that are only used once they are known"""
from numba import njit
from numpy import flatnonzero, full, isnan, maximum, nan, zeros
from pandas_ta._typing import Any, Array, Int, IntFloat



def on_valid(kernel: Any, *arrays: Array, args: tuple = ()) -> Any:
    """The results of a compiled loop that has not to deal with missing
    values: it does not get the bars with one."""
    missing = isnan(sum(arrays))
    if not missing.any():
        return kernel(*arrays, *args)
    results = kernel(*[x[~missing] for x in arrays], *args)
    single = not isinstance(results, tuple)
    results = (results,) if single else results
    expanded = [full((*x.shape[:-1], missing.size), nan) for x in results]
    for x, y in zip(expanded, results):
        x[..., ~missing] = y
    return expanded[0] if single else expanded


def swing_points(high: Array, low: Array, percent: IntFloat, count: Int) -> Any:
    """The last ```count``` swings that are known on each bar

    A swing high is known once the price is some percent below it, and a swing
    low once it is some percent above it.

    Returns:
        Prices and bars of the swings, the last one first, if the last one is
        a high (1) or a low (-1), and if it is known since this bar.
    """
    prices, bars, kinds, known = on_valid(
        nb_swing_points, high, low, args=(percent / 100, count)
    )
    missing = isnan(high + low)
    if missing.any():  # The number of the bar among all of them
        found = ~isnan(bars)
        bars[found] = flatnonzero(~missing)[bars[found].astype(int)]
    return prices, bars, kinds, known


@njit(cache=True)
def nb_swing_points(high, low, part, count):
    m = high.size
    prices, bars = full((count, m), nan), full((count, m), nan)
    kinds, known = full(m, nan), zeros(m)
    last_prices, last_bars = full(count, nan), full(count, nan)
    kind, extreme, bar = 0.0, nan, 0
    for i in range(m):
        found = False
        if kind == 0:
            kind, extreme, bar = 1.0, high[i], i
        elif kind > 0:
            if high[i] > extreme:
                extreme, bar = high[i], i
            else:
                found = low[i] <= extreme * (1 - part)
        elif low[i] < extreme:
            extreme, bar = low[i], i
        else:
            found = high[i] >= extreme * (1 + part)
        if found:
            last_prices[1:] = last_prices[:-1].copy()
            last_bars[1:] = last_bars[:-1].copy()
            last_prices[0], last_bars[0] = extreme, bar
            kind, bar = -kind, i
            extreme = high[i] if kind > 0 else low[i]
            known[i] = 1.0
        prices[:, i], bars[:, i] = last_prices, last_bars
        if not isnan(last_prices[0]):
            kinds[i] = -kind
    return prices, bars, kinds, known


def similar(a: Array, b: Array, part: IntFloat) -> Array:
    """Whether the difference is not larger than a part of the larger one"""
    return abs(a - b) <= part * maximum(abs(a), abs(b))


@njit(cache=True)
def nb_is_swing(x, i, left, right, sign):
    """Whether bar i is the only highest (1) or lowest (-1) one"""
    for j in range(i - left, i + right + 1):
        if j != i and not sign * x[j] < sign * x[i]:
            return False
    return True
