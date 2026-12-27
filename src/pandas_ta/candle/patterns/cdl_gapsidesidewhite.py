# -*- coding: utf-8 -*-
import numpy as np
from numpy import where
from pandas import Series
from pandas_ta._typing import Any, DictLike, Int, IntFloat
from pandas_ta.candle.patterns._math import (
    CandleArrays,
    CandleSetting,
    candle_average,
    candle_avg_period,
    candles_ago,
    run_pattern,
)



def _signals(color, real_body, open_, body_hi, body_lo, near_1, equal_1, out, start_idx):
    ago = candles_ago(start_idx, len(out))
    found = (
        (((body_lo[ago(1)] > body_hi[ago(2)]) & (body_lo[ago(0)] > body_hi[ago(2)])) | ((body_hi[ago(1)] < body_lo[ago(2)]) & (body_hi[ago(0)] < body_lo[ago(2)])))
        & (color[ago(1)] == 1)  # 2nd: white
        & (color[ago(0)] == 1)  # 3rd: white
        & (real_body[ago(0)] >= real_body[ago(1)] - near_1[ago(0)])  # same size
        & (real_body[ago(0)] <= real_body[ago(1)] + near_1[ago(0)])
        & (open_[ago(0)] >= open_[ago(1)] - equal_1[ago(0)])  # same open
        & (open_[ago(0)] <= open_[ago(1)] + equal_1[ago(0)])
    )
    out[ago(0)] = where(found, where(body_lo[ago(1)] > body_hi[ago(2)], 100, -100), 0)


def _detect(ca: CandleArrays, out: np.ndarray, **kwargs: Any) -> None:
    # Lookback: max(Near, Equal) + 2
    start_idx = max(candle_avg_period(CandleSetting.Near), candle_avg_period(CandleSetting.Equal)) + 2
    if start_idx >= len(out):
        return

    _signals(
        ca.color,
        ca.real_body,
        ca.open,
        ca.body_high,
        ca.body_low,
        candle_average(ca, CandleSetting.Near, 1, start_idx),
        candle_average(ca, CandleSetting.Equal, 1, start_idx),
        out,
        start_idx,
    )


def cdl_gapsidesidewhite(
    open_: Series, high: Series, low: Series, close: Series,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Gap Side-by-Side White Lines

    Two white candles of about the same size and the same open, whose
    real bodies both gap away from the candle before them: up (bullish)
    or down (bearish).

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
        open_, high, low, close, _detect, "CDL_GAPSIDESIDEWHITE",
        scalar=scalar, offset=offset, **kwargs
    )
