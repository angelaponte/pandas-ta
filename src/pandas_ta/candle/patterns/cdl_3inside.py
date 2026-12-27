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



def _signals(real_body, color, close, open_, body_hi, body_lo, body_long_2, body_short_1, out, start_idx):
    ago = candles_ago(start_idx, len(out))
    found = (
        (real_body[ago(2)] > body_long_2[ago(0)])
        & (real_body[ago(1)] <= body_short_1[ago(0)])
        & (body_hi[ago(1)] < body_hi[ago(2)])
        & (body_lo[ago(1)] > body_lo[ago(2)])
        & (
            ((color[ago(2)] == 1) & (color[ago(0)] == -1) & (close[ago(0)] < open_[ago(2)]))
            | ((color[ago(2)] == -1) & (color[ago(0)] == 1) & (close[ago(0)] > open_[ago(2)]))
        )
    )
    out[ago(0)] = where(found, -color[ago(2)] * 100, 0)


def _detect(ca, out, **kwargs):
    start_idx = max(candle_avg_period(CandleSetting.BodyLong), candle_avg_period(CandleSetting.BodyShort)) + 2
    if start_idx >= len(out):
        return

    _signals(
        ca.real_body,
        ca.color,
        ca.close,
        ca.open,
        ca.body_high,
        ca.body_low,
        candle_average(ca, CandleSetting.BodyLong, 2, start_idx),
        candle_average(ca, CandleSetting.BodyShort, 1, start_idx),
        out,
        start_idx,
    )


def cdl_3inside(
    open_: Series, high: Series, low: Series, close: Series,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Three Inside Up/Down

    A long candle, a short candle whose real body lies inside the first
    one's, then a candle of the opposite color to the first that closes
    beyond the first candle's open: above it after a black first candle
    (bullish), below it after a white one (bearish).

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
        open_, high, low, close, _detect, "CDL_3INSIDE",
        scalar=scalar, offset=offset, **kwargs
    )
