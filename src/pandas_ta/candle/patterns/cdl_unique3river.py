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



def _signals(real_body, color, open_, low, close, body_long_2, body_short, out, start_idx):
    ago = candles_ago(start_idx, len(out))
    found = (
        (real_body[ago(2)] > body_long_2[ago(0)])
        & (color[ago(2)] == -1)
        & (color[ago(1)] == -1)
        & (close[ago(1)] > close[ago(2)])
        & (open_[ago(1)] <= open_[ago(2)])
        & (low[ago(1)] < low[ago(2)])
        & (real_body[ago(0)] < body_short[ago(0)])
        & (color[ago(0)] == 1)
        & (open_[ago(0)] > low[ago(1)])
    )
    out[ago(0)] = where(found, 100, 0)


def _detect(ca, out, **kwargs):
    start_idx = max(candle_avg_period(CandleSetting.BodyLong), candle_avg_period(CandleSetting.BodyShort)) + 2
    if start_idx >= len(out):
        return

    _signals(
        ca.real_body,
        ca.color,
        ca.open,
        ca.low,
        ca.close,
        candle_average(ca, CandleSetting.BodyLong, 2, start_idx),
        candle_average(ca, CandleSetting.BodyShort, 0, start_idx),
        out,
        start_idx,
    )


def cdl_unique3river(
    open_: Series, high: Series, low: Series, close: Series,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Unique Three River

    A long black candle, a black candle with a lower low that closes
    above the first close and opens no higher than the first open, then
    a short white candle that opens above the second low.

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
        open_, high, low, close, _detect, "CDL_UNIQUE3RIVER",
        scalar=scalar, offset=offset, **kwargs
    )
