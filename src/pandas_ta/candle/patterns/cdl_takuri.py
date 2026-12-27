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



def _signals(real_body, upper_shadow, lower_shadow, body_doji, shadow_very_short, shadow_very_long, out, start_idx):
    ago = candles_ago(start_idx, len(out))
    found = (real_body[ago(0)] <= body_doji[ago(0)]) & (upper_shadow[ago(0)] < shadow_very_short[ago(0)]) & (lower_shadow[ago(0)] > shadow_very_long[ago(0)])
    out[ago(0)] = where(found, 100, 0)


def _detect(ca: CandleArrays, out: np.ndarray, **kwargs: Any) -> None:
    start_idx = max(candle_avg_period(s) for s in (CandleSetting.BodyDoji, CandleSetting.ShadowVeryShort, CandleSetting.ShadowVeryLong))
    if start_idx >= len(out):
        return

    _signals(
        ca.real_body,
        ca.upper_shadow,
        ca.lower_shadow,
        candle_average(ca, CandleSetting.BodyDoji, 0, start_idx),
        candle_average(ca, CandleSetting.ShadowVeryShort, 0, start_idx),
        candle_average(ca, CandleSetting.ShadowVeryLong, 0, start_idx),
        out,
        start_idx,
    )


def cdl_takuri(
    open_: Series, high: Series, low: Series, close: Series,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Takuri

    A dragonfly doji with a very long lower shadow: a doji with a very
    short upper shadow.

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
        open_, high, low, close, _detect, "CDL_TAKURI",
        scalar=scalar, offset=offset, **kwargs
    )
