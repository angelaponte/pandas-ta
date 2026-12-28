# -*- coding: utf-8 -*-
from numba import njit
from numpy import log, nan, sqrt, zeros
from numpy import power as np_power
from pandas import Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import v_float, v_offset, v_pos_default, v_series
from pandas_ta.utils._inputs import skip_missing


@njit(cache=True)
def nb_jma(x, pr, pow1, limit, bet, beta):
    """```limit``` is the maximum of the relative volatility"""
    sum_length = 10
    m = x.size
    result, volty, v_sum = zeros(m), zeros(m), zeros(m)
    det0 = det1 = 0.0
    result[0] = ma1 = upper = lower = x[0]
    for i in range(1, m):
        price = x[i]

        # Price volatility
        del1 = price - upper
        del2 = price - lower
        if abs(del1) != abs(del2):
            volty[i] = max(abs(del1), abs(del2))

        # Relative price volatility factor
        v_sum[i] = v_sum[i - 1] + \
            (volty[i] - volty[max(i - sum_length, 0)]) / sum_length
        avg_volty = v_sum[max(i - 65, 0):i + 1].mean()
        d_volty = 0.0 if avg_volty == 0 else volty[i] / avg_volty
        r_volty = max(1.0, min(limit, d_volty))

        # Jurik volatility bands
        power = r_volty ** pow1
        kv = bet ** sqrt(power)
        upper = price if del1 > 0 else price - kv * del1
        lower = price if del2 < 0 else price - kv * del2

        # Jurik Dynamic Factor
        alpha = beta ** power

        # 1st stage - preliminary smoothing by adaptive EMA
        ma1 = (1 - alpha) * price + alpha * ma1

        # 2nd stage - one more preliminary smoothing by Kalman filter
        det0 = (1 - beta) * (price - ma1) + beta * det0
        ma2 = ma1 + pr * det0

        # 3rd stage - final smoothing by unique Jurik adaptive filter
        det1 = (ma2 - result[i - 1]) * (1 - alpha) * (1 - alpha) + \
            alpha * alpha * det1
        result[i] = result[i - 1] + det1
    return result


@skip_missing
def jma(
    close: Series, length: Int = None, phase: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Jurik Moving Average

    This indicator, by Mark Jurik, attempts to eliminate noise. It claims
    to have extremely low lag, is very smooth and is responsive to gaps.

    Sources:
        * [mql5](https://c.mql5.com/forextsd/forum/164/jurik_1.pdf)
        * [prorealcode](https://www.prorealcode.com/prorealtime-indicators/jurik-volatility-bands/)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```7```
        phase (float): Phase value between [-100, 100]. Default: ```0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    _length = int(v_pos_default(length, 7))
    close = v_series(close, _length)

    if close is None:
        return

    phase = v_float(phase, 0.0)
    offset = v_offset(offset)

    # Calculate
    # Static variables
    length = 0.5 * (_length - 1)
    pr = 0.5 if phase < -100 else 2.5 if phase > 100 else 1.5 + phase * 0.01
    # The logarithm of zero is only needed for a length of 1
    length1 = max((log(sqrt(length)) / log(2.0)) + 2.0, 0) if length else 0
    pow1 = max(length1 - 2.0, 0.5)
    length2 = length1 * sqrt(length)
    bet = length2 / (length2 + 1)
    beta = 0.45 * (_length - 1) / (0.45 * (_length - 1) + 2.0)

    jma = nb_jma(
        close.to_numpy(), float(pr), float(pow1),
        float(np_power(length1, 1 / pow1)), float(bet), float(beta)
    )
    jma = Series(jma, index=close.index)
    jma.iloc[0:_length - 1] = nan

    # Offset
    if offset != 0:
        jma = jma.shift(offset)

    # Fill
    if "fillna" in kwargs:
        jma.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    jma.name = f"JMA_{_length}_{phase}"
    jma.category = "overlap"

    return jma
