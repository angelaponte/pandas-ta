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



def _signals(real_body, color, body_hi, body_lo, body_long_1, body_short, out, start_idx):
    ago = candles_ago(start_idx, len(out))
    # 1st: long  # 2nd: short
    found = (real_body[ago(1)] > body_long_1[ago(0)]) & (real_body[ago(0)] <= body_short[ago(0)])
    inside = (body_hi[ago(0)] < body_hi[ago(1)]) & (body_lo[ago(0)] > body_lo[ago(1)])
    # With an equal end of the real bodies it is 80
    inside_or_equal = (body_hi[ago(0)] <= body_hi[ago(1)]) & (body_lo[ago(0)] >= body_lo[ago(1)])
    out[ago(0)] = where(found & inside_or_equal, -color[ago(1)] * where(inside, 100, 80), 0)


def _detect(ca: CandleArrays, out: np.ndarray, **kwargs: Any) -> None:
    # Lookback: max(BodyShort, BodyLong) + 1
    start_idx = max(candle_avg_period(CandleSetting.BodyShort), candle_avg_period(CandleSetting.BodyLong)) + 1
    if start_idx >= len(out):
        return

    _signals(
        ca.real_body,
        ca.color,
        ca.body_high,
        ca.body_low,
        candle_average(ca, CandleSetting.BodyLong, 1, start_idx),
        candle_average(ca, CandleSetting.BodyShort, 0, start_idx),
        out,
        start_idx,
    )


def cdl_harami(
    open_: Series, high: Series, low: Series, close: Series,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Harami

    A long candle, then a short candle whose real body lies inside the
    first one's. Bullish after a black candle, bearish after a white
    one.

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
        (pd.Series): 100 (bullish) / -100 (bearish) / 0; 80 / -80 when one end
            of the two real bodies is equal.
    """
    return run_pattern(
        open_, high, low, close, _detect, "CDL_HARAMI",
        scalar=scalar, offset=offset, **kwargs
    )
