# -*- coding: utf-8 -*-
from numba import njit
from numpy import full, isnan, log, nan
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.overlap import hl2
from pandas_ta.utils import v_offset, v_pos_default, v_series
from pandas_ta.utils._inputs import skip_missing


@njit(cache=True)
def nb_fisher(position, length):
    m = position.size
    result = full(m, nan)
    v = last = 0.0
    for i in range(length - 1, m):
        v = 0.66 * position[i] + 0.67 * v
        if v < -0.99:
            v = -0.999
        if v > 0.99:
            v = 0.999
        result[i] = last = 0.5 * (log((1 + v) / (1 - v)) + last)
    return result


@skip_missing
def fisher(
    high: Series, low: Series, length: Int = None, signal: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Fisher Transform

    This indicator attempts to identify significant reversals through
    normalization.

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        length (int): The period. Default: ```9```
        signal (int): Signal period. Default: ```1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns

    Tip: Reversal Signal
        When the two lines cross.
    """
    # Validate
    length = v_pos_default(length, 9)
    signal = v_pos_default(signal, 1)
    _length = max(length, signal)
    high = v_series(high, _length)
    low = v_series(low, _length)

    if high is None or low is None:
        return

    offset = v_offset(offset)

    # Calculate
    hl2_ = hl2(high, low)
    highest_hl2 = hl2_.rolling(length).max()
    lowest_hl2 = hl2_.rolling(length).min()

    # A range is flat relative to its price, so that the result is the same
    # for low and high prices. A flat window is in the middle of its range.
    hlr = highest_hl2 - lowest_hl2
    flat = hlr <= 1e-12 * highest_hl2.abs()
    position = ((hl2_ - lowest_hl2) / hlr.mask(flat, 1.0)) - 0.5
    position = position.mask(flat, 0.0)

    fisher = Series(nb_fisher(position.to_numpy(), length), index=high.index)
    if all(isnan(fisher)):
        return  # Emergency Break

    signalma = fisher.shift(signal)

    # Offset
    if offset != 0:
        fisher = fisher.shift(offset)
        signalma = signalma.shift(offset)

    # Fill
    if "fillna" in kwargs:
        fisher.fillna(kwargs["fillna"], inplace=True)
        signalma.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    _props = f"_{length}_{signal}"
    fisher.name = f"FISHERT{_props}"
    signalma.name = f"FISHERTs{_props}"
    fisher.category = signalma.category = "momentum"

    data = {fisher.name: fisher, signalma.name: signalma}
    df = DataFrame(data, index=high.index)
    df.name = f"FISHERT{_props}"
    df.category = fisher.category

    return df
