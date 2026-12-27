# -*- coding: utf-8 -*-
from numpy import where
from pandas import Series
from pandas_ta._typing import Any, DictLike, Int, IntFloat
from pandas_ta.candle.patterns._math import (
    candles_ago,
    run_pattern,
)



def _signals(color, close, open_, out, start_idx):
    ago = candles_ago(start_idx, len(out))
    found = ((color[ago(1)] == 1) & (color[ago(2)] == -1) & (close[ago(1)] > open_[ago(2)]) & (open_[ago(1)] < close[ago(2)]) & (close[ago(0)] > close[ago(1)])) | (
        (color[ago(1)] == -1) & (color[ago(2)] == 1) & (open_[ago(1)] > close[ago(2)]) & (close[ago(1)] < open_[ago(2)]) & (close[ago(0)] < close[ago(1)])
    )
    out[ago(0)] = where(found, color[ago(1)] * 100, 0)


def _detect(ca, out, **kwargs):
    start_idx = 3
    if start_idx >= len(out):
        return

    _signals(ca.color, ca.close, ca.open, out, start_idx)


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
