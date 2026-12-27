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



def _signals(color, real_body, upper_shadow, O_, C, body_long_2, body_long_1, body_short, svs_1, near_2, near_1, out, start_idx):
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
        # 1st: long real body
        & (real_body[ago(2)] > body_long_2[ago(0)])
        # 2nd: long real body
        & (real_body[ago(1)] > body_long_1[ago(0)])
        # 2nd: very short upper shadow
        & (upper_shadow[ago(1)] < svs_1[ago(0)])
        # 2nd opens within/near 1st real body: opens above 1st open
        & (O_[ago(1)] > O_[ago(2)])
        # 2nd opens at or below 1st close + Near average
        & (O_[ago(1)] <= C[ago(2)] + near_2[ago(0)])
        # 3rd: small real body
        & (real_body[ago(0)] < body_short[ago(0)])
        # 3rd rides on the shoulder of 2nd real body
        & (O_[ago(0)] >= C[ago(1)] - real_body[ago(0)] - near_1[ago(0)])
    )
    out[ago(0)] = where(found, -100, 0)


def _detect(ca: CandleArrays, out: np.ndarray, **kwargs: Any) -> None:
    # Lookback: max(max(BodyLong, BodyShort),
    #               max(ShadowVeryShort, Near)) + 2
    settings = (CandleSetting.BodyLong, CandleSetting.BodyShort, CandleSetting.ShadowVeryShort, CandleSetting.Near)
    start_idx = max(candle_avg_period(s) for s in settings) + 2
    if start_idx >= len(out):
        return

    _signals(
        ca.color,
        ca.real_body,
        ca.upper_shadow,
        ca.open,
        ca.close,
        candle_average(ca, CandleSetting.BodyLong, 2, start_idx),
        candle_average(ca, CandleSetting.BodyLong, 1, start_idx),
        candle_average(ca, CandleSetting.BodyShort, 0, start_idx),
        candle_average(ca, CandleSetting.ShadowVeryShort, 1, start_idx),
        candle_average(ca, CandleSetting.Near, 2, start_idx),
        candle_average(ca, CandleSetting.Near, 1, start_idx),
        out,
        start_idx,
    )


def cdl_stalledpattern(
    open_: Series, high: Series, low: Series, close: Series,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Stalled Pattern

    Three white candlesticks with consecutively higher closes. The first
    two have long real bodies; the second has a very short upper shadow
    and opens within or near the first's real body. The third has a
    small real body that gaps away or rides on the shoulder of the
    second's body, signaling a potential reversal.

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
        open_, high, low, close, _detect, "CDL_STALLEDPATTERN",
        scalar=scalar, offset=offset, **kwargs
    )
