# -*- coding: utf-8 -*-
from math import cos, pi, sqrt

from numpy import empty, full, isnan, nan
from numba import njit
from pandas_ta._typing import Array, Int, IntFloat



@njit(cache=True)
def nb_two_pole_filter(x, c0, b, a, start):
    """The filter

    y[i] = c0 * (b[0] * x[i] + b[1] * x[i - 1] + b[2] * x[i - 2])
        + a[0] * y[i - 1] + a[1] * y[i - 2]

    where the values before the first one are ```x[0]``` and ```start```.
    """
    result = empty(x.size)
    x1 = x2 = x[0]
    y1 = y2 = start
    for i in range(x.size):
        y = c0 * (b[0] * x[i] + b[1] * x1 + b[2] * x2) + a[0] * y1 + a[1] * y2
        x2, x1 = x1, x[i]
        y2, y1 = y1, y
        result[i] = y
    return result


def swiss_army_knife(
    x: Array, kind: str, length: Int, delta: IntFloat = 0.1
) -> Array:
    """John Ehlers's Swiss Army Knife Indicator

    Several filters that only differ in their coefficients.

    Sources:
        * John F Ehlers, "Swiss Army Knife Indicator", Technical Analysis of
            Stocks & Commodities, January 2006

    Parameters:
        x (np.array): Values. Missing values at the start are skipped.
        kind (str): One of "gauss", "butter", "hp", "2php" and "bp".
        length (int): Period of the filter.
        delta (float): Half of the bandwidth of "bp".
    """
    first = int((~isnan(x)).argmax()) if x.size else 0
    result = full(x.size, nan)
    if first >= x.size or isnan(x[first]):
        return result

    angle = 2 * pi / length
    if kind == "hp":
        alpha = (cos(angle) + cos(angle - 0.5 * pi) - 1) / cos(angle)
        c0, b, a = 1 - 0.5 * alpha, (1.0, -1.0, 0.0), (1 - alpha, 0.0)
    elif kind == "bp":
        beta, gamma = cos(angle), 1 / cos(2 * angle * delta)
        alpha = gamma - sqrt(gamma * gamma - 1)
        c0, b = 0.5 * (1 - alpha), (1.0, 0.0, -1.0)
        a = (beta * (1 + alpha), -alpha)
    else:
        beta = 2.415 * (1 - cos(angle))
        alpha = -beta + sqrt(beta * beta + 2 * beta)
        a = (2 * (1 - alpha), -(1 - alpha) * (1 - alpha))
        if kind == "gauss":
            c0, b = alpha * alpha, (1.0, 0.0, 0.0)
        elif kind == "butter":
            c0, b = 0.25 * alpha * alpha, (1.0, 2.0, 1.0)
        else:  # "2php"
            c0, b = (1 - 0.5 * alpha) ** 2, (1.0, -2.0, 1.0)

    smooths = kind in ["gauss", "butter"]
    x = x[first:]
    result[first:] = nb_two_pole_filter(x, c0, b, a, x[0] if smooths else 0.0)
    if not smooths:
        result[first] = nan  # Always zero
    return result
