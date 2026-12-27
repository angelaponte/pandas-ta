# -*- coding: utf-8 -*-
import numpy as np
from numba import njit
from pandas import DataFrame, Series

from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.maps import Imports
from pandas_ta.utils import v_offset, v_pos_default, v_series, v_talib
from pandas_ta.utils._result import finish

DEGREES = 180 / np.pi


@njit(cache=True)
def _quadrature(y, i, scale):
    """Hilbert transform filter of ```y``` at position ```i```"""
    # The order of the terms matters: while the price is flat only the rounding
    # of this sum is left, and it decides the phase.
    return scale * (
        0.0962 * y[i] + 0.5769 * y[i - 2]
        - 0.5769 * y[i - 4] - 0.0962 * y[i - 6]
    )


@njit(cache=True)
def _blend(new, old):
    return 0.2 * new + 0.8 * old


@njit(cache=True)
def _clamp(value, low, high):
    """Limits the value, the lower limit wins. NaN stays NaN."""
    if value > high:
        value = high
    if value < low:
        value = low
    return value


@njit(cache=True)
def _mesa(price, fast, slow):
    first = 3
    size = price.size
    lead = np.zeros(size)
    follow = np.zeros(size)

    # Bar t is at position t + first: the longest lag, 6, of the first
    # calculated bar is then position 0.
    smooth = np.zeros(size + first)
    trendless = np.zeros(size + first)
    inphase = np.zeros(size + first)
    quad = np.zeros(size + first)

    period = phase = 0.0
    re_part = im_part = 0.0
    i2 = q2 = 0.0

    for t in range(first, size):
        i = t + first
        scale = 0.075 * period + 0.54

        smooth[i] = (
            4 * price[t] + 3 * price[t - 1] + 2 * price[t - 2] + price[t - 3]
        ) / 10
        trendless[i] = _quadrature(smooth, i, scale)
        quad[i] = _quadrature(trendless, i, scale)
        inphase[i] = trendless[i - 3]

        i2_before, q2_before = i2, q2
        i2 = _blend(inphase[i] - _quadrature(quad, i, scale), i2_before)
        q2 = _blend(quad[i] + _quadrature(inphase, i, scale), q2_before)

        # Bar by bar rotation of the phasor (i2, q2)
        re_part = _blend(i2 * i2_before + q2 * q2_before, re_part)
        im_part = _blend(i2 * q2_before - q2 * i2_before, im_part)

        cycle = 0.0
        if re_part != 0 and im_part != 0:
            turn = DEGREES * np.arctan(im_part / re_part)
            # The quotient can underflow to 0
            if turn != 0:
                cycle = 360 / turn
        cycle = _clamp(cycle, 0.67 * period, 1.5 * period)
        period = _blend(_clamp(cycle, 6.0, 50.0), period)

        phase_before = phase
        phase = 0.0
        if inphase[i] != 0:
            phase = DEGREES * np.arctan(quad[i] / inphase[i])
        step = _clamp(phase_before - phase, 1.0, np.inf)

        alpha = _clamp(fast / step, slow, fast)
        lead[t] = alpha * price[t] + (1 - alpha) * lead[t - 1]
        follow[t] = 0.5 * alpha * lead[t] + (1 - 0.5 * alpha) * follow[t - 1]

    return lead, follow


def mama(
    close: Series, fastlimit: IntFloat = None, slowlimit: IntFloat = None,
    prenan: Int = None, talib: bool = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """MESA Adaptive Moving Average

    This indicator, aka the Mother of All Moving Averages by John Ehlers,
    attempts to adapt to volatility by using a Hilbert Transform Discriminator

    Sources:
        * John F. Ehlers, "MESA Adaptive Moving Averages", Stocks & Commodities
            V19:9, 2001
        * [traders.com](http://traders.com/documentation/feedbk_docs/2014/01/traderstips.html)

    Parameters:
        close (pd.Series): ```close``` Series
        fastlimit (float): Fast limit. Default: ```0.5```
        slowlimit (float): Slow limit. Default: ```0.05```
        prenan (int): Number of first values that are missing. Ehlers
            starts after ```6``` and TA Lib after ```32```. Default: ```3```
        talib (bool): If installed, use TA Lib. Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns

    Tip:
        **FAMA** also included
    """
    close = v_series(close, 1)
    if close is None:
        return None

    fastlimit = v_pos_default(fastlimit, 0.5)
    slowlimit = v_pos_default(slowlimit, 0.05)
    prenan = int(v_pos_default(prenan, 3))
    use_talib = v_talib(talib) and Imports["talib"]
    offset = v_offset(offset)

    price = close.to_numpy()
    if use_talib:
        from talib import MAMA
        lead, follow = MAMA(price, fastlimit, slowlimit)
    else:
        lead, follow = _mesa(price, float(fastlimit), float(slowlimit))
        lead[:prenan] = np.nan
        follow[:prenan] = np.nan

    if np.isnan(lead).all() or np.isnan(follow).all():
        return None

    limits = f"_{fastlimit}_{slowlimit}"
    data = {f"MAMA{limits}": lead, f"FAMA{limits}": follow}
    return finish(
        data, f"MAMA{limits}", "overlap", close.index, offset, kwargs
    )
