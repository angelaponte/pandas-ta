# -*- coding: utf-8 -*-
from numpy import where
from pandas import Series
from pandas_ta._typing import Any, DictLike, Int, IntFloat
from pandas_ta.candle.patterns._math import (
    CandleSetting,
    candle_average,
    candle_avg_period,
    candles_ago,
    run_pattern,
)



def _signals(color, low, close, equal_2, out, start_idx):
    ago = candles_ago(start_idx, len(out))
    found = (
        (color[ago(2)] == -1)
        & (color[ago(1)] == 1)
        & (color[ago(0)] == -1)
        & (low[ago(1)] > close[ago(2)])
        & (close[ago(0)] <= close[ago(2)] + equal_2[ago(0)])
        & (close[ago(0)] >= close[ago(2)] - equal_2[ago(0)])
    )
    out[ago(0)] = where(found, 100, 0)


def _detect(ca, out, **kwargs):
    start_idx = candle_avg_period(CandleSetting.Equal) + 2
    if start_idx >= len(out):
        return

    _signals(ca.color, ca.low, ca.close, candle_average(ca, CandleSetting.Equal, 2, start_idx), out, start_idx)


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
