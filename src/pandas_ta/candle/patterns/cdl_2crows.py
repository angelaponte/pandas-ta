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



def _signals(color, real_body, body_hi, body_lo, open_, close, body_long_2, out, start_idx):
    ago = candles_ago(start_idx, len(out))
    found = (
        (color[ago(2)] == 1)  # 1st: white
        & (real_body[ago(2)] > body_long_2[ago(0)])  # long
        & (color[ago(1)] == -1)  # 2nd: black
        & (body_lo[ago(1)] > body_hi[ago(2)])  # gapping up
        & (color[ago(0)] == -1)  # 3rd: black
        & (open_[ago(0)] < open_[ago(1)])
        & (open_[ago(0)] > close[ago(1)])  # opening within 2nd rb
        & (close[ago(0)] > open_[ago(2)])
        & (close[ago(0)] < close[ago(2)])  # closing within 1st rb
    )
    out[ago(0)] = where(found, -100, 0)


def _detect(ca: CandleArrays, out: np.ndarray, **kwargs: Any) -> None:
    # Lookback: TA_CANDLEAVGPERIOD(BodyLong) + 2
    start_idx = candle_avg_period(CandleSetting.BodyLong) + 2
    if start_idx >= len(out):
        return

    _signals(
        ca.color,
        ca.real_body,
        ca.body_high,
        ca.body_low,
        ca.open,
        ca.close,
        candle_average(ca, CandleSetting.BodyLong, 2, start_idx),
        out,
        start_idx,
    )


def cdl_2crows(
    open_: Series, high: Series, low: Series, close: Series,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Two Crows

    A long white candle, a black candle whose real body gaps up, then a
    black candle that opens within the second real body and closes
    within the first.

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
        open_, high, low, close, _detect, "CDL_2CROWS",
        scalar=scalar, offset=offset, **kwargs
    )
