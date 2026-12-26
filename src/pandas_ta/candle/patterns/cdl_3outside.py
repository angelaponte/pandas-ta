# -*- coding: utf-8 -*-
from numba import njit
from pandas import Series
from pandas_ta._typing import Any, DictLike, Int, IntFloat
from pandas_ta.candle.patterns._math import (
    run_pattern,
)



@njit(cache=True)
def _detect_nb(color, close, open_, out, start_idx):
    for i in range(start_idx, len(out)):
        if (color[i - 1] == 1 and color[i - 2] == -1 and close[i - 1] > open_[i - 2] and open_[i - 1] < close[i - 2] and close[i] > close[i - 1]) or (
            color[i - 1] == -1 and color[i - 2] == 1 and open_[i - 1] > close[i - 2] and close[i - 1] < open_[i - 2] and close[i] < close[i - 1]
        ):
            out[i] = color[i - 1] * 100


def _detect(ca, out, **kwargs):
    start_idx = 3
    if start_idx >= len(out):
        return

    _detect_nb(ca.color, ca.close, ca.open, out, start_idx)


def cdl_3outside(
    open_: Series, high: Series, low: Series, close: Series,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Three Outside Up/Down

    A candle whose real body engulfs the previous one's of the opposite
    color, then a candle that closes further in the engulfing candle's
    direction.

    Sources:
        * [TA Lib](https://ta-lib.org)

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        scalar (float): Scalar. Default: ```100```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): Replaces ```na```'s with ```value```.

    Returns:
        (pd.Series): 100 (bullish) / -100 (bearish) / 0.
    """
    return run_pattern(
        open_, high, low, close, _detect, "CDL_3OUTSIDE",
        scalar=scalar, offset=offset, **kwargs
    )
