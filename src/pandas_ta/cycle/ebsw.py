# -*- coding: utf-8 -*-
from numba import njit
from numpy import cos, exp, full, nan, pi, sin, sqrt
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_bool, v_offset, v_pos_default, v_series
from pandas_ta.utils._inputs import skip_missing


@njit(cache=True)
def nb_ebsw(x, length, alpha1, c1, c2, c3):
    m = x.size
    result = full(m, nan)
    last_close, last_hp = x[0], 0.0
    f0 = f1 = 0.0  # The two prior filter values
    # The filters need about length bars until their start does not matter
    for i in range(1, m):
        # HighPass filter cyclic components whose periods are shorter than
        # Duration input
        hp = 0.5 * (1 + alpha1) * (x[i] - last_close) + alpha1 * last_hp

        # Smooth with a Super Smoother Filter from equation 3-3
        f2 = 0.5 * c1 * (hp + last_hp) + c2 * f1 + c3 * f0

        # 3 Bar average of wave amplitude and power. Normalize the Average
        # Wave to Square Root of the Average Power
        # Divided by the largest one, since the square of a small wave is zero
        if i >= length - 1:
            size = max(abs(f0), abs(f1), abs(f2))
            result[i] = 0.0
            if size > 0:
                a, b, c = f0 / size, f1 / size, f2 / size
                result[i] = (a + b + c) / sqrt(3 * (a * a + b * b + c * c))

        # Update past values
        last_close, last_hp = x[i], hp
        f0, f1 = f1, f2
    return result


@skip_missing
def ebsw(
    close: Series, length: Int = None, bars: Int = None,
    initial_version: bool = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Even Better SineWave

    This indicator attempts to quantify market cycles using a low pass filter.

    Sources:
        * [rengel8](https://github.com/rengel8)
        * J.F.Ehlers 'Cycle Analytics for Traders', 2014
        * [Pandas TA Issue #350](https://github.com/twopirllc/pandas-ta/issues/350)
        * [Proreal Code](https://www.prorealcode.com/prorealtime-indicators/even-better-sinewave/)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Max cycle/trend period. Values between ```40-48``` work
            as expected with minimum value: ```39```. Default: ```40```
        bars (int): Period of low pass filtering. Default: ```10```
        initial_version (bool): The first version of this function, which
            reacts faster. Default: ```False```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): Replaces ```na```'s with ```value```.

    Returns:
        (pd.Series): 1 column

    Note:
        The _default_ is more cycle oriented and seems to be less
        whipsaw-prune. The older version might offer earlier signals at medium
        and stronger reversals. Compared to TradingView, returns very close
        results but appears to be one bar earlier.
    """
    # Validate
    length = v_pos_default(length, 40)
    close = v_series(close, length)

    if close is None:
        return

    initial_version = v_bool(initial_version, False)
    bars = v_pos_default(bars, 10)
    offset = v_offset(offset)

    # Calculate
    # allow initial version to be used (more responsive/caution!)
    if initial_version:
        # not the default version that is active
        alpha1 = (1 - sin(360 / length)) / cos(360 / length)
        a1 = exp(-sqrt(2) * pi / bars)
        c2 = 2 * a1 * cos(sqrt(2) * 180 / bars)
    else:  # Default
        angle = 2 * pi / length
        alpha1 = (1 - sin(angle)) / cos(angle)
        ang = 2 ** .5 * pi / bars
        a1 = exp(-ang)
        c2 = 2 * a1 * cos(ang)
    c3 = -a1 ** 2
    c1 = 1 - c2 - c3

    ebsw = nb_ebsw(
        close.to_numpy(), length, float(alpha1),
        float(c1), float(c2), float(c3)
    )
    ebsw = Series(ebsw, index=close.index)

    # Offset
    if offset != 0:
        ebsw = ebsw.shift(offset)

    # Fill
    if "fillna" in kwargs:
        ebsw.fillna(kwargs["fillna"], inplace=True)
    # Name and Category
    ebsw.name = f"EBSW_{length}_{bars}"
    ebsw.category = "cycle"

    return ebsw
