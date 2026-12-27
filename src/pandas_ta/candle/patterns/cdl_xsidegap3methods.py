# -*- coding: utf-8 -*-
from numpy import where
from pandas import Series
from pandas_ta._typing import Any, DictLike, Int, IntFloat
from pandas_ta.candle.patterns._math import (
    candles_ago,
    run_pattern,
)



def _signals(color, open_, close, body_hi, body_lo, out, start_idx):
    ago = candles_ago(start_idx, len(out))
    found = (
        (color[ago(2)] == color[ago(1)])
        & (color[ago(1)] == -color[ago(0)])
        & (open_[ago(0)] < body_hi[ago(1)])
        & (open_[ago(0)] > body_lo[ago(1)])
        & (close[ago(0)] < body_hi[ago(2)])
        & (close[ago(0)] > body_lo[ago(2)])
        & (((color[ago(2)] == 1) & (body_lo[ago(1)] > body_hi[ago(2)])) | ((color[ago(2)] == -1) & (body_hi[ago(1)] < body_lo[ago(2)])))
    )
    out[ago(0)] = where(found, color[ago(2)] * 100, 0)


def _detect(ca, out, **kwargs):
    start_idx = 2
    if start_idx >= len(out):
        return

    body_hi = ca.body_high
    body_lo = ca.body_low

    _signals(ca.color, ca.open, ca.close, body_hi, body_lo, out, start_idx)


def cdl_xsidegap3methods(
    open_: Series, high: Series, low: Series, close: Series,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Upside/Downside Gap Three Methods

    Two candles of the same color with a gap between their real bodies
    in their direction, then a candle of the opposite color that opens
    within the second real body and closes within the first. The first
    two give the direction.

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
        open_, high, low, close, _detect, "CDL_XSIDEGAP3METHODS",
        scalar=scalar, offset=offset, **kwargs
    )
