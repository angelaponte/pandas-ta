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
from pandas_ta.utils import v_lowerbound



def _signals(real_body, color, O_, H, C, body_hi, body_lo, body_long_4, body_short_3, body_short_2, body_short_1, out, start_idx, penetration):
    ago = candles_ago(start_idx, len(out))
    found = (
        # 1st long, then 3 small
        (real_body[ago(4)] > body_long_4[ago(0)])
        & (real_body[ago(3)] < body_short_3[ago(0)])
        & (real_body[ago(2)] < body_short_2[ago(0)])
        & (real_body[ago(1)] < body_short_1[ago(0)])
        # white, black, ?, ?, white
        & (color[ago(4)] == 1)
        & (color[ago(3)] == -1)
        & (color[ago(0)] == 1)
        # upside gap 1st to 2nd
        & (body_lo[ago(3)] > body_hi[ago(4)])
        # 3rd to 4th hold within 1st: part of real body within 1st body
        & (minimum(O_[ago(2)], C[ago(2)]) < C[ago(4)])
        & (minimum(O_[ago(1)], C[ago(1)]) < C[ago(4)])
        # reaction days penetrate first body less than penetration %
        & (minimum(O_[ago(2)], C[ago(2)]) > C[ago(4)] - real_body[ago(4)] * penetration)
        & (minimum(O_[ago(1)], C[ago(1)]) > C[ago(4)] - real_body[ago(4)] * penetration)
        # 2nd to 4th are falling
        & (maximum(C[ago(2)], O_[ago(2)]) < O_[ago(3)])
        & (maximum(C[ago(1)], O_[ago(1)]) < maximum(C[ago(2)], O_[ago(2)]))
        # 5th opens above the prior close
        & (O_[ago(0)] > C[ago(1)])
        # 5th closes above the highest high of the reaction days
        & (C[ago(0)] > maximum(maximum(H[ago(3)], H[ago(2)]), H[ago(1)]))
    )
    out[ago(0)] = where(found, 100, 0)  # Always bullish


def _detect(ca: CandleArrays, out: np.ndarray, **kwargs: Any) -> None:
    penetration = kwargs["penetration"]

    # Lookback: max(TA_CANDLEAVGPERIOD(BodyShort), TA_CANDLEAVGPERIOD(BodyLong)) + 4
    start_idx = max(candle_avg_period(CandleSetting.BodyShort), candle_avg_period(CandleSetting.BodyLong)) + 4
    if start_idx >= len(out):
        return

    _signals(
        ca.real_body,
        ca.color,
        ca.open,
        ca.high,
        ca.close,
        ca.body_high,
        ca.body_low,
        candle_average(ca, CandleSetting.BodyLong, 4, start_idx),
        candle_average(ca, CandleSetting.BodyShort, 3, start_idx),
        candle_average(ca, CandleSetting.BodyShort, 2, start_idx),
        candle_average(ca, CandleSetting.BodyShort, 1, start_idx),
        out,
        start_idx,
        penetration,
    )


def cdl_mathold(
    open_: Series, high: Series, low: Series, close: Series,
    penetration: IntFloat = None,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Mat Hold

    A 5-candle bullish continuation pattern. Begins with a long white
    candle, followed by a small black candle that gaps up and two more small
    candles that fall back into the first candle's body (by less than
    ```penetration``` of it), then a white candle that closes above the
    highest high of the reaction days.

    Sources:
        * [TA Lib](https://ta-lib.org)

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        penetration (float): How far, as a fraction of the first body, the
            later candles may fall into it. Default: ```0.5```
        scalar (float): Scalar. Default: ```100```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): Replaces ```na```'s with ```value```.

    Returns:
        (pd.Series): 100 (bullish) / 0.
    """
    penetration = v_lowerbound(penetration, 0, 0.5, strict=False)
    return run_pattern(
        open_, high, low, close, _detect, "CDL_MATHOLD",
        scalar=scalar, offset=offset, penetration=penetration, **kwargs
    )
