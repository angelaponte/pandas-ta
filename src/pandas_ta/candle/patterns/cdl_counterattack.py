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



def _signals(color, real_body, close, body_long_1, body_long_0, equal_1, out, start_idx):
    ago = candles_ago(start_idx, len(out))
    found = (
        (color[ago(1)] == -color[ago(0)])  # opposite candles
        & (real_body[ago(1)] > body_long_1[ago(0)])  # 1st long
        & (real_body[ago(0)] > body_long_0[ago(0)])  # 2nd long
        & (close[ago(0)] <= close[ago(1)] + equal_1[ago(0)])  # equal closes
        & (close[ago(0)] >= close[ago(1)] - equal_1[ago(0)])
    )
    out[ago(0)] = where(found, color[ago(0)] * 100, 0)


def _detect(ca: CandleArrays, out: np.ndarray, **kwargs: Any) -> None:
    # Lookback: max(Equal, BodyLong) + 1
    start_idx = max(candle_avg_period(CandleSetting.Equal), candle_avg_period(CandleSetting.BodyLong)) + 1
    if start_idx >= len(out):
        return

    _signals(
        ca.color,
        ca.real_body,
        ca.close,
        candle_average(ca, CandleSetting.BodyLong, 1, start_idx),
        candle_average(ca, CandleSetting.BodyLong, 0, start_idx),
        candle_average(ca, CandleSetting.Equal, 1, start_idx),
        out,
        start_idx,
    )


def cdl_counterattack(
    open_: Series, high: Series, low: Series, close: Series,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Counterattack

    Two long candles of opposite color with equal closes. The second
    candle's color gives the direction.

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
        open_, high, low, close, _detect, "CDL_COUNTERATTACK",
        scalar=scalar, offset=offset, **kwargs
    )
