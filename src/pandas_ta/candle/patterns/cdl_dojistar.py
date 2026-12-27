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



def _signals(real_body, color, body_hi, body_lo, body_long_1, body_doji, out, start_idx):
    ago = candles_ago(start_idx, len(out))
    found = (
        (real_body[ago(1)] > body_long_1[ago(0)])
        & (real_body[ago(0)] <= body_doji[ago(0)])
        & (((color[ago(1)] == 1) & (body_lo[ago(0)] > body_hi[ago(1)])) | ((color[ago(1)] == -1) & (body_hi[ago(0)] < body_lo[ago(1)])))
    )
    out[ago(0)] = where(found, -color[ago(1)] * 100, 0)


def _detect(ca: CandleArrays, out: np.ndarray, **kwargs: Any) -> None:
    start_idx = max(candle_avg_period(CandleSetting.BodyLong), candle_avg_period(CandleSetting.BodyDoji)) + 1
    if start_idx >= len(out):
        return

    _signals(
        ca.real_body,
        ca.color,
        ca.body_high,
        ca.body_low,
        candle_average(ca, CandleSetting.BodyLong, 1, start_idx),
        candle_average(ca, CandleSetting.BodyDoji, 0, start_idx),
        out,
        start_idx,
    )


def cdl_dojistar(
    open_: Series, high: Series, low: Series, close: Series,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Doji Star

    A long candle, then a doji whose real body gaps away in its
    direction: down after a black candle (bullish), up after a white one
    (bearish).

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
        open_, high, low, close, _detect, "CDL_DOJISTAR",
        scalar=scalar, offset=offset, **kwargs
    )
