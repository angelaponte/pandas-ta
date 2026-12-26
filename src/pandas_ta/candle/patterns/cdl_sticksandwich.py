# -*- coding: utf-8 -*-
from numba import njit
from pandas import Series
from pandas_ta._typing import Any, DictLike, Int, IntFloat
from pandas_ta.candle.patterns._math import (
    CandleSetting,
    candle_average,
    candle_avg_period,
    run_pattern,
)



@njit(cache=True)
def _detect_nb(color, low, close, equal_2, out, start_idx):
    for i in range(start_idx, len(out)):
        if (
            color[i - 2] == -1
            and color[i - 1] == 1
            and color[i] == -1
            and low[i - 1] > close[i - 2]
            and close[i] <= close[i - 2] + equal_2[i]
            and close[i] >= close[i - 2] - equal_2[i]
        ):
            out[i] = 100


def _detect(ca, out, **kwargs):
    start_idx = candle_avg_period(CandleSetting.Equal) + 2
    if start_idx >= len(out):
        return

    _detect_nb(ca.color, ca.low, ca.close, candle_average(ca, CandleSetting.Equal, 2, start_idx), out, start_idx)


def cdl_sticksandwich(
    open_: Series, high: Series, low: Series, close: Series,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Stick Sandwich

    A black candle, a white candle whose low is above the first close,
    then a black candle that closes at the first close.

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
        (pd.Series): 100 (bullish) / 0.
    """
    return run_pattern(
        open_, high, low, close, _detect, "CDL_STICKSANDWICH",
        scalar=scalar, offset=offset, **kwargs
    )
