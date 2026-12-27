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



def _signals(color, real_body, upper_shadow, O_, C, ss_2, ss_1, ss_0, shadow_long, near_2, near_1, far_2, far_1, body_long_2, out, start_idx):
    ago = candles_ago(start_idx, len(out))
    found = (
        # 1st white
        (color[ago(2)] == 1)
        # 2nd white
        & (color[ago(1)] == 1)
        # 3rd white
        & (color[ago(0)] == 1)
        # Consecutive higher closes
        & (C[ago(0)] > C[ago(1)])
        & (C[ago(1)] > C[ago(2)])
        # 2nd opens within/near 1st real body
        & (O_[ago(1)] > O_[ago(2)])
        & (O_[ago(1)] <= C[ago(2)] + near_2[ago(0)])
        # 3rd opens within/near 2nd real body
        & (O_[ago(0)] > O_[ago(1)])
        & (O_[ago(0)] <= C[ago(1)] + near_1[ago(0)])
        # 1st: long real body
        & (real_body[ago(2)] > body_long_2[ago(0)])
        # 1st: short upper shadow
        & (upper_shadow[ago(2)] < ss_2[ago(0)])
        # Signs of weakening (any of 4 sub-conditions)
        & (
            # Sub-condition 1: 2nd far smaller than 1st AND
            # 3rd not longer than 2nd
            ((real_body[ago(1)] < real_body[ago(2)] - far_2[ago(0)]) & (real_body[ago(0)] < real_body[ago(1)] + near_1[ago(0)]))
            # Sub-condition 2: 3rd far smaller than 2nd
            | (real_body[ago(0)] < real_body[ago(1)] - far_1[ago(0)])
            # Sub-condition 3: progressively smaller bodies AND
            # (3rd or 2nd has non-short upper shadow)
            | (
                (real_body[ago(0)] < real_body[ago(1)])
                & (real_body[ago(1)] < real_body[ago(2)])
                & ((upper_shadow[ago(0)] > ss_0[ago(0)]) | (upper_shadow[ago(1)] > ss_1[ago(0)]))
            )
            # Sub-condition 4: 3rd smaller than 2nd AND
            # 3rd has long upper shadow
            | ((real_body[ago(0)] < real_body[ago(1)]) & (upper_shadow[ago(0)] > shadow_long[ago(0)]))
        )
    )
    out[ago(0)] = where(found, -100, 0)  # Always bearish


def _detect(ca: CandleArrays, out: np.ndarray, **kwargs: Any) -> None:
    settings = (CandleSetting.ShadowLong, CandleSetting.ShadowShort, CandleSetting.Far, CandleSetting.Near, CandleSetting.BodyLong)
    # Lookback: max(all avg periods) + 2
    start_idx = max(candle_avg_period(s) for s in settings) + 2
    if start_idx >= len(out):
        return

    _signals(
        ca.color,
        ca.real_body,
        ca.upper_shadow,
        ca.open,
        ca.close,
        candle_average(ca, CandleSetting.ShadowShort, 2, start_idx),
        candle_average(ca, CandleSetting.ShadowShort, 1, start_idx),
        candle_average(ca, CandleSetting.ShadowShort, 0, start_idx),
        candle_average(ca, CandleSetting.ShadowLong, 0, start_idx),
        candle_average(ca, CandleSetting.Near, 2, start_idx),
        candle_average(ca, CandleSetting.Near, 1, start_idx),
        candle_average(ca, CandleSetting.Far, 2, start_idx),
        candle_average(ca, CandleSetting.Far, 1, start_idx),
        candle_average(ca, CandleSetting.BodyLong, 2, start_idx),
        out,
        start_idx,
    )


def cdl_advanceblock(
    open_: Series, high: Series, low: Series, close: Series,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Advance Block

    A 3-candle bearish reversal pattern. Three consecutive white candles
    with consecutively higher closes, each opening within or near the
    previous real body. The first has a long body with a short upper
    shadow. Signs of weakening appear: progressively smaller real bodies,
    relatively long upper shadows, or the second/third candle being far
    shorter than the prior one.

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
        (pd.Series): -100 (bearish) / 0.
    """
    return run_pattern(
        open_, high, low, close, _detect, "CDL_ADVANCEBLOCK",
        scalar=scalar, offset=offset, **kwargs
    )
