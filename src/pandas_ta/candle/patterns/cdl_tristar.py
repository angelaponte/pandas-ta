# -*- coding: utf-8 -*-
from numpy import maximum, minimum, where
from pandas import Series
from pandas_ta._typing import Any, DictLike, Int, IntFloat
from pandas_ta.candle.patterns._math import (
    CandleSetting,
    candle_average,
    candle_avg_period,
    candles_ago,
    run_pattern,
)



def _signals(real_body, open_, close, body_hi, body_lo, body_doji_2, out, start_idx):
    ago = candles_ago(start_idx, len(out))
    # TA-Lib checks all three candles against the average before the 1st
    doji = body_doji_2[ago(0)]
    found = (real_body[ago(2)] <= doji) & (real_body[ago(1)] <= doji) & (real_body[ago(0)] <= doji)
    bearish = (body_lo[ago(1)] > body_hi[ago(2)]) & (body_hi[ago(0)] < maximum(open_[ago(1)], close[ago(1)]))
    bullish = (body_hi[ago(1)] < body_lo[ago(2)]) & (minimum(open_[ago(0)], close[ago(0)]) > body_lo[ago(1)])
    out[ago(0)] = where(found & bullish, 100, where(found & bearish, -100, 0))


def _detect(ca, out, **kwargs):
    start_idx = candle_avg_period(CandleSetting.BodyDoji) + 2
    if start_idx >= len(out):
        return

    _signals(
        ca.real_body,
        ca.open,
        ca.close,
        ca.body_high,
        ca.body_low,
        candle_average(ca, CandleSetting.BodyDoji, 2, start_idx),
        out,
        start_idx,
    )


def cdl_tristar(
    open_: Series, high: Series, low: Series, close: Series,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Tristar

    Three doji, the second gapping away from the first: up, with the
    third body below the top of the second (bearish), or down, with the
    third body above the bottom of the second (bullish).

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
        open_, high, low, close, _detect, "CDL_TRISTAR",
        scalar=scalar, offset=offset, **kwargs
    )
