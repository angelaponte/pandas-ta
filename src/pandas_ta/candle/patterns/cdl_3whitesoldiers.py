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



def _signals(color, upper_shadow, real_body, O_, C, svs_2, svs_1, svs_0, near_2, near_1, far_2, far_1, body_short, out, start_idx):
    ago = candles_ago(start_idx, len(out))
    found = (
        # 1st white
        (color[ago(2)] == 1)
        # 1st: very short upper shadow
        & (upper_shadow[ago(2)] < svs_2[ago(0)])
        # 2nd white
        & (color[ago(1)] == 1)
        # 2nd: very short upper shadow
        & (upper_shadow[ago(1)] < svs_1[ago(0)])
        # 3rd white
        & (color[ago(0)] == 1)
        # 3rd: very short upper shadow
        & (upper_shadow[ago(0)] < svs_0[ago(0)])
        # Consecutive higher closes
        & (C[ago(0)] > C[ago(1)])
        & (C[ago(1)] > C[ago(2)])
        # 2nd opens within/near 1st real body
        & (O_[ago(1)] > O_[ago(2)])
        & (O_[ago(1)] <= C[ago(2)] + near_2[ago(0)])
        # 3rd opens within/near 2nd real body
        & (O_[ago(0)] > O_[ago(1)])
        & (O_[ago(0)] <= C[ago(1)] + near_1[ago(0)])
        # 2nd not far shorter than 1st
        & (real_body[ago(1)] > real_body[ago(2)] - far_2[ago(0)])
        # 3rd not far shorter than 2nd
        & (real_body[ago(0)] > real_body[ago(1)] - far_1[ago(0)])
        # 3rd: not short real body
        & (real_body[ago(0)] > body_short[ago(0)])
    )
    out[ago(0)] = where(found, 100, 0)  # Always bullish


def _detect(ca: CandleArrays, out: np.ndarray, **kwargs: Any) -> None:
    start_idx = max(candle_avg_period(s) for s in (CandleSetting.ShadowVeryShort, CandleSetting.BodyShort, CandleSetting.Far, CandleSetting.Near)) + 2
    if start_idx >= len(out):
        return

    _signals(
        ca.color,
        ca.upper_shadow,
        ca.real_body,
        ca.open,
        ca.close,
        candle_average(ca, CandleSetting.ShadowVeryShort, 2, start_idx),
        candle_average(ca, CandleSetting.ShadowVeryShort, 1, start_idx),
        candle_average(ca, CandleSetting.ShadowVeryShort, 0, start_idx),
        candle_average(ca, CandleSetting.Near, 2, start_idx),
        candle_average(ca, CandleSetting.Near, 1, start_idx),
        candle_average(ca, CandleSetting.Far, 2, start_idx),
        candle_average(ca, CandleSetting.Far, 1, start_idx),
        candle_average(ca, CandleSetting.BodyShort, 0, start_idx),
        out,
        start_idx,
    )


def cdl_3whitesoldiers(
    open_: Series, high: Series, low: Series, close: Series,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Three Advancing White Soldiers

    A 3-candle bullish reversal pattern. Three consecutive white
    (bullish) candles with consecutively higher closes. Each candle
    opens within or near the previous real body and has very short
    upper shadows. Each candle must not be far shorter than the prior
    one, and the third must not be short.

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
        open_, high, low, close, _detect, "CDL_3WHITESOLDIERS",
        scalar=scalar, offset=offset, **kwargs
    )
