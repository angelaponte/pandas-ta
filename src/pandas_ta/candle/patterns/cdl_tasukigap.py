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



def _signals(color, real_body, open_, close, body_hi, body_lo, near_1, out, start_idx):
    ago = candles_ago(start_idx, len(out))
    found = (
        (body_lo[ago(1)] > body_hi[ago(2)])
        & (color[ago(1)] == 1)
        & (color[ago(0)] == -1)
        & (open_[ago(0)] < close[ago(1)])
        & (open_[ago(0)] > open_[ago(1)])
        & (close[ago(0)] < open_[ago(1)])
        & (close[ago(0)] > body_hi[ago(2)])
        & (abs(real_body[ago(1)] - real_body[ago(0)]) < near_1[ago(0)])
    ) | (
        (body_hi[ago(1)] < body_lo[ago(2)])
        & (color[ago(1)] == -1)
        & (color[ago(0)] == 1)
        & (open_[ago(0)] < open_[ago(1)])
        & (open_[ago(0)] > close[ago(1)])
        & (close[ago(0)] > open_[ago(1)])
        & (close[ago(0)] < body_lo[ago(2)])
        & (abs(real_body[ago(1)] - real_body[ago(0)]) < near_1[ago(0)])
    )
    out[ago(0)] = where(found, color[ago(1)] * 100, 0)


def _detect(ca, out, **kwargs):
    start_idx = candle_avg_period(CandleSetting.Near) + 2
    if start_idx >= len(out):
        return

    _signals(
        ca.color,
        ca.real_body,
        ca.open,
        ca.close,
        ca.body_high,
        ca.body_low,
        candle_average(ca, CandleSetting.Near, 1, start_idx),
        out,
        start_idx,
    )


def cdl_tasukigap(
    open_: Series, high: Series, low: Series, close: Series,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Tasuki Gap

    Two candles with a gap between their real bodies, up to a white
    candle (bullish) or down to a black one (bearish), then a candle of
    the opposite color and about the same size that opens within the
    second real body and closes inside the gap.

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
        open_, high, low, close, _detect, "CDL_TASUKIGAP",
        scalar=scalar, offset=offset, **kwargs
    )
