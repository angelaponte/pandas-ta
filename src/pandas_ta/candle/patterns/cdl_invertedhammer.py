# -*- coding: utf-8 -*-
import numpy as np
from numba import njit
from pandas import Series
from pandas_ta._typing import Any, DictLike, Int, IntFloat
from pandas_ta.candle.patterns._math import (
    CandleArrays,
    CandleSetting,
    candle_average,
    candle_avg_period,
    run_pattern,
)



@njit(cache=True)
def _detect_nb(real_body, upper_shadow, lower_shadow, body_hi, body_lo, body_short, shadow_long, shadow_very_short, out, start_idx):
    for i in range(start_idx, len(out)):
        if (
            real_body[i] < body_short[i]
            and upper_shadow[i] > shadow_long[i]
            and lower_shadow[i] < shadow_very_short[i]
            and body_hi[i] < body_lo[i - 1]
        ):
            out[i] = 100


def _detect(ca: CandleArrays, out: np.ndarray, **kwargs: Any) -> None:
    start_idx = max(candle_avg_period(s) for s in (CandleSetting.BodyShort, CandleSetting.ShadowLong, CandleSetting.ShadowVeryShort)) + 1
    if start_idx >= len(out):
        return

    _detect_nb(
        ca.real_body,
        ca.upper_shadow,
        ca.lower_shadow,
        ca.body_high,
        ca.body_low,
        candle_average(ca, CandleSetting.BodyShort, 0, start_idx),
        candle_average(ca, CandleSetting.ShadowLong, 0, start_idx),
        candle_average(ca, CandleSetting.ShadowVeryShort, 0, start_idx),
        out,
        start_idx,
    )


def cdl_invertedhammer(
    open_: Series, high: Series, low: Series, close: Series,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Inverted Hammer

    A small real body with a long upper shadow and a very short lower
    shadow, whose body gaps down from the previous one's.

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
        open_, high, low, close, _detect, "CDL_INVERTEDHAMMER",
        scalar=scalar, offset=offset, **kwargs
    )
