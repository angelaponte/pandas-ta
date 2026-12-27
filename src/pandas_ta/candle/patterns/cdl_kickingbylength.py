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



def _signals(color, real_body, upper_shadow, lower_shadow, hi, lo, body_long_1, body_long_0, svs_1, svs_0, out, start_idx):
    ago = candles_ago(start_idx, len(out))
    found = (
        (color[ago(1)] == -color[ago(0)])
        & (real_body[ago(1)] > body_long_1[ago(0)])
        & (upper_shadow[ago(1)] < svs_1[ago(0)])
        & (lower_shadow[ago(1)] < svs_1[ago(0)])
        & (real_body[ago(0)] > body_long_0[ago(0)])
        & (upper_shadow[ago(0)] < svs_0[ago(0)])
        & (lower_shadow[ago(0)] < svs_0[ago(0)])
        & (((color[ago(1)] == -1) & (lo[ago(0)] > hi[ago(1)])) | ((color[ago(1)] == 1) & (hi[ago(0)] < lo[ago(1)])))
    )
    out[ago(0)] = where(found, where(real_body[ago(0)] > real_body[ago(1)], color[ago(0)], color[ago(1)]) * 100, 0)


def _detect(ca, out, **kwargs):
    start_idx = max(candle_avg_period(CandleSetting.ShadowVeryShort), candle_avg_period(CandleSetting.BodyLong)) + 1
    if start_idx >= len(out):
        return

    _signals(
        ca.color,
        ca.real_body,
        ca.upper_shadow,
        ca.lower_shadow,
        ca.high,
        ca.low,
        candle_average(ca, CandleSetting.BodyLong, 1, start_idx),
        candle_average(ca, CandleSetting.BodyLong, 0, start_idx),
        candle_average(ca, CandleSetting.ShadowVeryShort, 1, start_idx),
        candle_average(ca, CandleSetting.ShadowVeryShort, 0, start_idx),
        out,
        start_idx,
    )


def cdl_kickingbylength(
    open_: Series, high: Series, low: Series, close: Series,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Kicking by Length

    Two marubozu (long candles with very short shadows) of opposite
    color with a gap between them, as in Kicking. The color of the
    longer one gives the direction.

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
        open_, high, low, close, _detect, "CDL_KICKINGBYLENGTH",
        scalar=scalar, offset=offset, **kwargs
    )
