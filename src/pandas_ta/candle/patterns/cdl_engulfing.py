# -*- coding: utf-8 -*-
import numpy as np
from numba import njit
from pandas import Series
from pandas_ta._typing import Any, DictLike, Int, IntFloat
from pandas_ta.candle.patterns._math import (
    CandleArrays,
    run_pattern,
)



@njit(cache=True)
def _detect_nb(color, open_, close, out, start_idx):
    for i in range(start_idx, len(out)):
        bullish = (
            color[i] == 1
            and color[i - 1] == -1
            and ((close[i] >= open_[i - 1] and open_[i] < close[i - 1]) or (close[i] > open_[i - 1] and open_[i] <= close[i - 1]))
        )
        bearish = (
            color[i] == -1
            and color[i - 1] == 1
            and ((open_[i] >= close[i - 1] and close[i] < open_[i - 1]) or (open_[i] > close[i - 1] and close[i] <= open_[i - 1]))
        )
        if bullish or bearish:
            if open_[i] != close[i - 1] and close[i] != open_[i - 1]:
                out[i] = color[i] * 100
            else:
                out[i] = color[i] * 80


def _detect(ca: CandleArrays, out: np.ndarray, **kwargs: Any) -> None:
    # Lookback: 2 (no candle settings needed)
    start_idx = 2
    if start_idx >= len(out):
        return

    _detect_nb(ca.color, ca.open, ca.close, out, start_idx)


def cdl_engulfing(
    open_: Series, high: Series, low: Series, close: Series,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Engulfing

    A candle whose real body engulfs the previous one's of the opposite
    color. The second candle's color gives the direction.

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
        (pd.Series): 100 (bullish) / -100 (bearish) / 0; 80 / -80 when one end
            of the two real bodies is equal.
    """
    return run_pattern(
        open_, high, low, close, _detect, "CDL_ENGULFING",
        scalar=scalar, offset=offset, **kwargs
    )
