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



def _signals(color, real_body, lower_shadow, upper_shadow, O_, H, L, C, body_long_2, shadow_long_2, svs_1, svs_0, body_short, out, start_idx):
    ago = candles_ago(start_idx, len(out))
    found = (
        # All three candles are black
        (color[ago(2)] == -1)
        & (color[ago(1)] == -1)
        & (color[ago(0)] == -1)
        # 1st: long body
        & (real_body[ago(2)] > body_long_2[ago(0)])
        # 1st: long lower shadow
        & (lower_shadow[ago(2)] > shadow_long_2[ago(0)])
        # 2nd: smaller candle
        & (real_body[ago(1)] < real_body[ago(2)])
        # 2nd: opens higher than 1st close but within 1st range
        & (O_[ago(1)] > C[ago(2)])
        & (O_[ago(1)] <= H[ago(2)])
        # 2nd: trades lower than 1st close
        & (L[ago(1)] < C[ago(2)])
        # 2nd: but not lower than 1st low
        & (L[ago(1)] >= L[ago(2)])
        # 2nd: has a lower shadow (not very short)
        & (lower_shadow[ago(1)] > svs_1[ago(0)])
        # 3rd: small marubozu (short body)
        & (real_body[ago(0)] < body_short[ago(0)])
        # 3rd: very short lower shadow
        & (lower_shadow[ago(0)] < svs_0[ago(0)])
        # 3rd: very short upper shadow
        & (upper_shadow[ago(0)] < svs_0[ago(0)])
        # 3rd: engulfed by 2nd candle's range
        & (L[ago(0)] > L[ago(1)])
        & (H[ago(0)] < H[ago(1)])
    )
    out[ago(0)] = where(found, 100, 0)  # Always bullish


def _detect(ca: CandleArrays, out: np.ndarray, **kwargs: Any) -> None:
    settings = (CandleSetting.ShadowVeryShort, CandleSetting.ShadowLong, CandleSetting.BodyLong, CandleSetting.BodyShort)
    # Lookback: max(all avg periods) + 2
    start_idx = max(candle_avg_period(s) for s in settings) + 2
    if start_idx >= len(out):
        return

    _signals(
        ca.color,
        ca.real_body,
        ca.lower_shadow,
        ca.upper_shadow,
        ca.open,
        ca.high,
        ca.low,
        ca.close,
        candle_average(ca, CandleSetting.BodyLong, 2, start_idx),
        candle_average(ca, CandleSetting.ShadowLong, 2, start_idx),
        candle_average(ca, CandleSetting.ShadowVeryShort, 1, start_idx),
        candle_average(ca, CandleSetting.ShadowVeryShort, 0, start_idx),
        candle_average(ca, CandleSetting.BodyShort, 0, start_idx),
        out,
        start_idx,
    )


def cdl_3starsinsouth(
    open_: Series, high: Series, low: Series, close: Series,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Three Stars In The South

    A 3-candle bullish reversal pattern. All three candles are bearish.
    The first is a long black candle with a long lower shadow. The second
    is a smaller black candle that opens higher than the first's close but
    within the first's range, trades lower than the first's close but not
    lower than its low, and has a lower shadow. The third is a small black
    marubozu engulfed by the second candle's range.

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
        open_, high, low, close, _detect, "CDL_3STARSINSOUTH",
        scalar=scalar, offset=offset, **kwargs
    )
