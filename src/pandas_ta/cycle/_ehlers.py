# -*- coding: utf-8 -*-
"""Filters of John Ehlers, with the constants of his listings"""
from math import cos, exp, pi, sin

from numba import njit
from numpy import empty, full, nan, zeros
from pandas import Series
from pandas_ta._typing import Array, Callable, Int, IntFloat, Tuple



def smoother(length: Int) -> Tuple[IntFloat, IntFloat]:
    """Coefficients of the two previous values of the SuperSmoother"""
    a1 = exp(-1.414 * 3.14159 / length)
    return 2 * a1 * cos(1.414 * pi / length), -a1 * a1


@njit(cache=True)
def nb_high_pass(x, c0, c1, c2, start):
    """High pass filter with two poles. It is zero before ```start```, the
    steady state of a constant price."""
    result = zeros(x.size)
    for i in range(start, x.size):
        x2 = x[i - 2] if i > 1 else x[0]
        y2 = result[i - 2] if i > 1 else 0.0
        result[i] = c0 * (x[i] - 2 * x[i - 1] + x2) + c1 * result[i - 1] + c2 * y2
    return result


@njit(cache=True)
def nb_super_smoother(x, c2, c3):
    """SuperSmoother of a value that starts at zero"""
    c1 = 1 - c2 - c3
    result = empty(x.size)
    x1 = y1 = y2 = 0.0
    for i in range(x.size):
        result[i] = 0.5 * c1 * (x[i] + x1) + c2 * y1 + c3 * y2
        x1, y2, y1 = x[i], y1, result[i]
    return result


@njit(cache=True)
def nb_peak_ratio(x, decay):
    """Ratio of the value and its largest recent size, that decays"""
    result, peak = zeros(x.size), 0.0
    for i in range(x.size):
        peak = max(decay * peak, abs(x[i]))
        if peak > 0:
            result[i] = x[i] / peak
    return result


def roofing_coefficients(length: Int) -> Tuple[IntFloat, IntFloat, IntFloat]:
    angle = 0.707 * 2 * pi / length
    alpha = (cos(angle) + sin(angle) - 1) / cos(angle)
    return (1 - alpha / 2) ** 2, 2 * (1 - alpha), -(1 - alpha) ** 2


def filtered(close: Series, function: Callable, start: Int) -> Array:
    """Applies the function to the prices, without the missing ones, and
    removes the first ```start``` values, for which the filter is not ready"""
    result = full(close.size, nan)
    valid = close.notna().to_numpy().nonzero()[0]
    if valid.size > start:
        values = function(close.to_numpy()[valid])
        result[valid[start:]] = values[start:]
    return result
