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



def _signals(color, real_body, open_, upper_shadow, lower_shadow, body_long, equal_1, shadow_very_short, out, start_idx):
    ago = candles_ago(start_idx, len(out))
    found = (
        (color[ago(1)] == -color[ago(0)])
        & (open_[ago(0)] <= open_[ago(1)] + equal_1[ago(0)])
        & (open_[ago(0)] >= open_[ago(1)] - equal_1[ago(0)])
        & (real_body[ago(0)] > body_long[ago(0)])
        & (((color[ago(0)] == 1) & (lower_shadow[ago(0)] < shadow_very_short[ago(0)])) | ((color[ago(0)] == -1) & (upper_shadow[ago(0)] < shadow_very_short[ago(0)])))
    )
    out[ago(0)] = where(found, color[ago(0)] * 100, 0)


def _detect(ca, out, **kwargs):
    start_idx = max(candle_avg_period(s) for s in (CandleSetting.ShadowVeryShort, CandleSetting.BodyLong, CandleSetting.Equal)) + 1
    if start_idx >= len(out):
        return

    _signals(
        ca.color,
        ca.real_body,
        ca.open,
        ca.upper_shadow,
        ca.lower_shadow,
        candle_average(ca, CandleSetting.BodyLong, 0, start_idx),
        candle_average(ca, CandleSetting.Equal, 1, start_idx),
        candle_average(ca, CandleSetting.ShadowVeryShort, 0, start_idx),
        out,
        start_idx,
    )


def cdl_separatinglines(
    open_: Series, high: Series, low: Series, close: Series,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Separating Lines

    Two candles of opposite color with the same open, the second a belt
    hold: a long white candle with a very short lower shadow (bullish)
    or a long black candle with a very short upper shadow (bearish).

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
        open_, high, low, close, _detect, "CDL_SEPARATINGLINES",
        scalar=scalar, offset=offset, **kwargs
    )
