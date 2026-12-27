# -*- coding: utf-8 -*-
import numpy as np
from numpy import maximum, minimum, where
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



def _signals(real_body, color, O_, H, L, C, body_long_4, body_short_3, body_short_2, body_short_1, body_long_0, out, start_idx):
    ago = candles_ago(start_idx, len(out))
    found = (
        # 1st long, then 3 small, 5th long
        (real_body[ago(4)] > body_long_4[ago(0)])
        & (real_body[ago(3)] < body_short_3[ago(0)])
        & (real_body[ago(2)] < body_short_2[ago(0)])
        & (real_body[ago(1)] < body_short_1[ago(0)])
        & (real_body[ago(0)] > body_long_0[ago(0)])
        # white, 3 black, white  ||  black, 3 white, black
        & (color[ago(4)] == -color[ago(3)])
        & (color[ago(3)] == color[ago(2)])
        & (color[ago(2)] == color[ago(1)])
        & (color[ago(1)] == -color[ago(0)])
        # 2nd to 4th hold within 1st: part of real body within 1st range
        & (minimum(O_[ago(3)], C[ago(3)]) < H[ago(4)])
        & (maximum(O_[ago(3)], C[ago(3)]) > L[ago(4)])
        & (minimum(O_[ago(2)], C[ago(2)]) < H[ago(4)])
        & (maximum(O_[ago(2)], C[ago(2)]) > L[ago(4)])
        & (minimum(O_[ago(1)], C[ago(1)]) < H[ago(4)])
        & (maximum(O_[ago(1)], C[ago(1)]) > L[ago(4)])
        # 2nd to 4th are falling (rising)
        & (C[ago(2)] * color[ago(4)] < C[ago(3)] * color[ago(4)])
        & (C[ago(1)] * color[ago(4)] < C[ago(2)] * color[ago(4)])
        # 5th opens above (below) the prior close
        & (O_[ago(0)] * color[ago(4)] > C[ago(1)] * color[ago(4)])
        # 5th closes above (below) the 1st close
        & (C[ago(0)] * color[ago(4)] > C[ago(4)] * color[ago(4)])
    )
    out[ago(0)] = where(found, 100 * color[ago(4)], 0)


def _detect(ca: CandleArrays, out: np.ndarray, **kwargs: Any) -> None:
    # Lookback: max(TA_CANDLEAVGPERIOD(BodyShort), TA_CANDLEAVGPERIOD(BodyLong)) + 4
    start_idx = max(candle_avg_period(CandleSetting.BodyShort), candle_avg_period(CandleSetting.BodyLong)) + 4
    if start_idx >= len(out):
        return

    _signals(
        ca.real_body,
        ca.color,
        ca.open,
        ca.high,
        ca.low,
        ca.close,
        candle_average(ca, CandleSetting.BodyLong, 4, start_idx),
        candle_average(ca, CandleSetting.BodyShort, 3, start_idx),
        candle_average(ca, CandleSetting.BodyShort, 2, start_idx),
        candle_average(ca, CandleSetting.BodyShort, 1, start_idx),
        candle_average(ca, CandleSetting.BodyLong, 0, start_idx),
        out,
        start_idx,
    )


def cdl_risefall3methods(
    open_: Series, high: Series, low: Series, close: Series,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Rising/Falling Three Methods

    A 5-candle continuation pattern. Rising Three Methods: long white
    candle, three small declining black candles held within the first's
    range, then a long white candle closing above the first's close.
    Falling Three Methods is the bearish mirror.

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
        (pd.Series): 100 (rising) / -100 (falling) / 0.
    """
    return run_pattern(
        open_, high, low, close, _detect, "CDL_RISEFALL3METHODS",
        scalar=scalar, offset=offset, **kwargs
    )
