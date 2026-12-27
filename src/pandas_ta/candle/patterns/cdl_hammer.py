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



def _signals(real_body, lower_shadow, upper_shadow, body_lo, low, body_short, shadow_long, shadow_very_short, near_1, out, start_idx):
    ago = candles_ago(start_idx, len(out))
    found = (
        (real_body[ago(0)] < body_short[ago(0)])
        & (lower_shadow[ago(0)] > shadow_long[ago(0)])
        & (upper_shadow[ago(0)] < shadow_very_short[ago(0)])
        & (body_lo[ago(0)] <= low[ago(1)] + near_1[ago(0)])
    )
    out[ago(0)] = where(found, 100, 0)


def _detect(ca: CandleArrays, out: np.ndarray, **kwargs: Any) -> None:
    settings = (CandleSetting.BodyShort, CandleSetting.ShadowLong, CandleSetting.ShadowVeryShort, CandleSetting.Near)
    # Lookback: max of all periods + 1 (extra bar for i-1 reference)
    start_idx = max(candle_avg_period(s) for s in settings) + 1
    if start_idx >= len(out):
        return

    _signals(
        ca.real_body,
        ca.lower_shadow,
        ca.upper_shadow,
        ca.body_low,
        ca.low,
        candle_average(ca, CandleSetting.BodyShort, 0, start_idx),
        candle_average(ca, CandleSetting.ShadowLong, 0, start_idx),
        candle_average(ca, CandleSetting.ShadowVeryShort, 0, start_idx),
        candle_average(ca, CandleSetting.Near, 1, start_idx),
        out,
        start_idx,
    )


def cdl_hammer(
    open_: Series, high: Series, low: Series, close: Series,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Hammer

    A small real body with a long lower shadow and a very short upper
    shadow, whose body lies below or near the previous low.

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
        open_, high, low, close, _detect, "CDL_HAMMER",
        scalar=scalar, offset=offset, **kwargs
    )
