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



def _signals(color, lower_shadow, O_, H, C, svs_2, svs_1, svs_0, out, start_idx):
    ago = candles_ago(start_idx, len(out))
    found = (
        # Prior candle (i-3) is white
        (color[ago(3)] == 1)
        # 1st black
        & (color[ago(2)] == -1)
        # very short lower shadow
        & (lower_shadow[ago(2)] < svs_2[ago(0)])
        # 2nd black
        & (color[ago(1)] == -1)
        # very short lower shadow
        & (lower_shadow[ago(1)] < svs_1[ago(0)])
        # 3rd black
        & (color[ago(0)] == -1)
        # very short lower shadow
        & (lower_shadow[ago(0)] < svs_0[ago(0)])
        # 2nd black opens within 1st black's real body
        & (O_[ago(1)] < O_[ago(2)])
        & (O_[ago(1)] > C[ago(2)])
        # 3rd black opens within 2nd black's real body
        & (O_[ago(0)] < O_[ago(1)])
        & (O_[ago(0)] > C[ago(1)])
        # 1st black closes under prior candle's high
        & (H[ago(3)] > C[ago(2)])
        # Three declining closes
        & (C[ago(2)] > C[ago(1)])
        & (C[ago(1)] > C[ago(0)])
    )
    out[ago(0)] = where(found, -100, 0)


def _detect(ca: CandleArrays, out: np.ndarray, **kwargs: Any) -> None:
    # Lookback: TA_CANDLEAVGPERIOD(ShadowVeryShort) + 3
    start_idx = candle_avg_period(CandleSetting.ShadowVeryShort) + 3
    if start_idx >= len(out):
        return

    _signals(
        ca.color,
        ca.lower_shadow,
        ca.open,
        ca.high,
        ca.close,
        candle_average(ca, CandleSetting.ShadowVeryShort, 2, start_idx),
        candle_average(ca, CandleSetting.ShadowVeryShort, 1, start_idx),
        candle_average(ca, CandleSetting.ShadowVeryShort, 0, start_idx),
        out,
        start_idx,
    )


def cdl_3blackcrows(
    open_: Series, high: Series, low: Series, close: Series,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Three Black Crows

    Three consecutive declining black (bearish) candlesticks, each with
    very short lower shadows. Each candle after the first opens within
    the prior candle's real body. The first candle's close is below the
    preceding white candle's high.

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
        open_, high, low, close, _detect, "CDL_3BLACKCROWS",
        scalar=scalar, offset=offset, **kwargs
    )
