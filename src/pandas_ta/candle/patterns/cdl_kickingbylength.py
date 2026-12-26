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
def _detect_nb(color, real_body, upper_shadow, lower_shadow, hi, lo, body_long_1, body_long_0, svs_1, svs_0, out, start_idx):
    for i in range(start_idx, len(out)):
        if (
            color[i - 1] == -color[i]
            and real_body[i - 1] > body_long_1[i]
            and upper_shadow[i - 1] < svs_1[i]
            and lower_shadow[i - 1] < svs_1[i]
            and real_body[i] > body_long_0[i]
            and upper_shadow[i] < svs_0[i]
            and lower_shadow[i] < svs_0[i]
            and ((color[i - 1] == -1 and lo[i] > hi[i - 1]) or (color[i - 1] == 1 and hi[i] < lo[i - 1]))
        ):
            out[i] = color[i if real_body[i] > real_body[i - 1] else i - 1] * 100


def _detect(ca, out, **kwargs):
    start_idx = max(candle_avg_period(CandleSetting.ShadowVeryShort), candle_avg_period(CandleSetting.BodyLong)) + 1
    if start_idx >= len(out):
        return

    _detect_nb(
        ca.color,
        ca.real_body,
        ca.upper_shadow,
        ca.lower_shadow,
        ca.high,
        ca.low,
        candle_average(ca, CandleSetting.BodyLong, 1, start_idx),
        candle_average(ca, CandleSetting.BodyLong, 0, start_idx),
        candle_average(ca, CandleSetting.ShadowVeryShort, 1, start_idx),
        candle_average(ca, CandleSetting.ShadowVeryShort, 0, start_idx),
        out,
        start_idx,
    )


def cdl_kickingbylength(
    open_: Series, high: Series, low: Series, close: Series,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Kicking by Length

    Two marubozu (long candles with very short shadows) of opposite
    color with a gap between them, as in Kicking. The color of the
    longer one gives the direction.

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
        open_, high, low, close, _detect, "CDL_KICKINGBYLENGTH",
        scalar=scalar, offset=offset, **kwargs
    )
