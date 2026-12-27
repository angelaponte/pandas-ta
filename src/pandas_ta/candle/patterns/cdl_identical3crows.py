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



def _signals(color, lower_shadow, O_, C, svs_2, svs_1, svs_0, equal_2, equal_1, out, start_idx):
    ago = candles_ago(start_idx, len(out))
    found = (
        # 1st black
        (color[ago(2)] == -1)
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
        # Three declining closes
        & (C[ago(2)] > C[ago(1)])
        & (C[ago(1)] > C[ago(0)])
        # 2nd opens very close to 1st close
        & (O_[ago(1)] <= C[ago(2)] + equal_2[ago(0)])
        & (O_[ago(1)] >= C[ago(2)] - equal_2[ago(0)])
        # 3rd opens very close to 2nd close
        & (O_[ago(0)] <= C[ago(1)] + equal_1[ago(0)])
        & (O_[ago(0)] >= C[ago(1)] - equal_1[ago(0)])
    )
    out[ago(0)] = where(found, -100, 0)


def _detect(ca: CandleArrays, out: np.ndarray, **kwargs: Any) -> None:
    # Lookback: max(TA_CANDLEAVGPERIOD(ShadowVeryShort),
    #               TA_CANDLEAVGPERIOD(Equal)) + 2
    start_idx = max(candle_avg_period(CandleSetting.ShadowVeryShort), candle_avg_period(CandleSetting.Equal)) + 2
    if start_idx >= len(out):
        return

    _signals(
        ca.color,
        ca.lower_shadow,
        ca.open,
        ca.close,
        candle_average(ca, CandleSetting.ShadowVeryShort, 2, start_idx),
        candle_average(ca, CandleSetting.ShadowVeryShort, 1, start_idx),
        candle_average(ca, CandleSetting.ShadowVeryShort, 0, start_idx),
        candle_average(ca, CandleSetting.Equal, 2, start_idx),
        candle_average(ca, CandleSetting.Equal, 1, start_idx),
        out,
        start_idx,
    )


def cdl_identical3crows(
    open_: Series, high: Series, low: Series, close: Series,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Identical Three Crows

    Three consecutive declining black (bearish) candlesticks, each with
    very short lower shadows. Each candle after the first opens at or
    very close to the prior candle's close (the "identical" open
    distinguishes this from regular Three Black Crows).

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
        open_, high, low, close, _detect, "CDL_IDENTICAL3CROWS",
        scalar=scalar, offset=offset, **kwargs
    )
