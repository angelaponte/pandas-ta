# -*- coding: utf-8 -*-
from numba import njit
from pandas import Series
from pandas_ta._typing import Any, DictLike, Int, IntFloat
from pandas_ta.candle.patterns._math import (
    CandleSetting,
    candle_average,
    candle_avg_period,
    run_pattern,
)



@njit(cache=True)
def _detect_nb(color, real_body, open_, close, body_hi, body_lo, body_long_2, body_short_1, out, start_idx):
    for i in range(start_idx, len(out)):
        if (
            color[i - 2] == 1
            and real_body[i - 2] > body_long_2[i]
            and color[i - 1] == -1
            and real_body[i - 1] <= body_short_1[i]
            and body_lo[i - 1] > body_hi[i - 2]
            and color[i] == -1
            and open_[i] > open_[i - 1]
            and close[i] < close[i - 1]
            and close[i] > close[i - 2]
        ):
            out[i] = -100


def _detect(ca, out, **kwargs):
    start_idx = max(candle_avg_period(CandleSetting.BodyLong), candle_avg_period(CandleSetting.BodyShort)) + 2
    if start_idx >= len(out):
        return

    _detect_nb(
        ca.color,
        ca.real_body,
        ca.open,
        ca.close,
        ca.body_high,
        ca.body_low,
        candle_average(ca, CandleSetting.BodyLong, 2, start_idx),
        candle_average(ca, CandleSetting.BodyShort, 1, start_idx),
        out,
        start_idx,
    )


def cdl_upsidegap2crows(
    open_: Series, high: Series, low: Series, close: Series,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Upside Gap Two Crows

    A long white candle, a short black candle whose real body gaps up,
    then a black candle that engulfs the second real body and still
    closes above the first close.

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
        open_, high, low, close, _detect, "CDL_UPSIDEGAP2CROWS",
        scalar=scalar, offset=offset, **kwargs
    )
