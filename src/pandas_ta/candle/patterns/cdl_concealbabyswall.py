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



def _signals(color, lower_shadow, upper_shadow, H, L, C, body_hi, body_lo, svs_3, svs_2, svs_1, out, start_idx):
    ago = candles_ago(start_idx, len(out))
    found = (
        # All four candles are black
        (color[ago(3)] == -1)
        & (color[ago(2)] == -1)
        & (color[ago(1)] == -1)
        & (color[ago(0)] == -1)
        # 1st: marubozu (very short shadows)
        & (lower_shadow[ago(3)] < svs_3[ago(0)])
        & (upper_shadow[ago(3)] < svs_3[ago(0)])
        # 2nd: marubozu (very short shadows)
        & (lower_shadow[ago(2)] < svs_2[ago(0)])
        & (upper_shadow[ago(2)] < svs_2[ago(0)])
        # 3rd: opens gapping down
        & (body_hi[ago(1)] < body_lo[ago(2)])
        # 3rd: HAS an upper shadow
        & (upper_shadow[ago(1)] > svs_1[ago(0)])
        # 3rd upper shadow extends into the prior body
        & (H[ago(1)] > C[ago(2)])
        # 4th: engulfs the 3rd including the shadows
        & (H[ago(0)] > H[ago(1)])
        & (L[ago(0)] < L[ago(1)])
    )
    out[ago(0)] = where(found, 100, 0)  # Always bullish


def _detect(ca: CandleArrays, out: np.ndarray, **kwargs: Any) -> None:
    # Lookback: TA_CANDLEAVGPERIOD(ShadowVeryShort) + 3
    start_idx = candle_avg_period(CandleSetting.ShadowVeryShort) + 3
    if start_idx >= len(out):
        return

    _signals(
        ca.color,
        ca.lower_shadow,
        ca.upper_shadow,
        ca.high,
        ca.low,
        ca.close,
        ca.body_high,
        ca.body_low,
        candle_average(ca, CandleSetting.ShadowVeryShort, 3, start_idx),
        candle_average(ca, CandleSetting.ShadowVeryShort, 2, start_idx),
        candle_average(ca, CandleSetting.ShadowVeryShort, 1, start_idx),
        out,
        start_idx,
    )


def cdl_concealbabyswall(
    open_: Series, high: Series, low: Series, close: Series,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Concealing Baby Swallow

    A 4-candle bullish reversal pattern. All four candles are bearish.
    The first two are marubozu (very short shadows). The third opens
    gapping down but has an upper shadow that reaches into the second
    candle's body. The fourth completely engulfs the third (including
    shadows).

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
        open_, high, low, close, _detect, "CDL_CONCEALBABYSWALL",
        scalar=scalar, offset=offset, **kwargs
    )
