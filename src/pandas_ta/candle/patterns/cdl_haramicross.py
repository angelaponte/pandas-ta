# -*- coding: utf-8 -*-
from numpy import maximum, where
from pandas import Series
from pandas_ta._typing import Any, DictLike, Int, IntFloat
from pandas_ta.candle.patterns._math import (
    CandleSetting,
    candle_average,
    candle_avg_period,
    candles_ago,
    run_pattern,
)



def _signals(real_body, color, body_hi, body_lo, close, open_, body_long_1, body_doji, out, start_idx):
    ago = candles_ago(start_idx, len(out))
    found = (real_body[ago(1)] > body_long_1[ago(0)]) & (real_body[ago(0)] <= body_doji[ago(0)])
    prior_hi = maximum(close[ago(1)], open_[ago(1)])
    inside = (body_hi[ago(0)] < prior_hi) & (body_lo[ago(0)] > body_lo[ago(1)])
    # With an equal end of the real bodies it is 80
    inside_or_equal = (body_hi[ago(0)] <= prior_hi) & (body_lo[ago(0)] >= body_lo[ago(1)])
    out[ago(0)] = where(found & inside_or_equal, -color[ago(1)] * where(inside, 100, 80), 0)


def _detect(ca, out, **kwargs):
    start_idx = max(candle_avg_period(CandleSetting.BodyLong), candle_avg_period(CandleSetting.BodyDoji)) + 1
    if start_idx >= len(out):
        return

    _signals(
        ca.real_body,
        ca.color,
        ca.body_high,
        ca.body_low,
        ca.close,
        ca.open,
        candle_average(ca, CandleSetting.BodyLong, 1, start_idx),
        candle_average(ca, CandleSetting.BodyDoji, 0, start_idx),
        out,
        start_idx,
    )


def cdl_haramicross(
    open_: Series, high: Series, low: Series, close: Series,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Harami Cross

    A long candle, then a doji whose real body lies inside the first
    one's. Bullish after a black candle, bearish after a white one.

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
        open_, high, low, close, _detect, "CDL_HARAMICROSS",
        scalar=scalar, offset=offset, **kwargs
    )
