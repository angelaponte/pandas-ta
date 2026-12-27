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



def _signals(color, O_, C, near_3, near_2, out, start_idx):
    ago = candles_ago(start_idx, len(out))
    found = (
        # Three candles with same color
        (color[ago(3)] == color[ago(2)])
        & (color[ago(2)] == color[ago(1)])
        # 4th opposite color
        & (color[ago(0)] == -color[ago(1)])
        # 2nd opens within/near 1st real body
        & (O_[ago(2)] >= minimum(O_[ago(3)], C[ago(3)]) - near_3[ago(0)])
        & (O_[ago(2)] <= maximum(O_[ago(3)], C[ago(3)]) + near_3[ago(0)])
        # 3rd opens within/near 2nd real body
        & (O_[ago(1)] >= minimum(O_[ago(2)], C[ago(2)]) - near_2[ago(0)])
        & (O_[ago(1)] <= maximum(O_[ago(2)], C[ago(2)]) + near_2[ago(0)])
        & (
            (
                # If three white
                (color[ago(1)] == 1)
                # Consecutive higher closes
                & (C[ago(1)] > C[ago(2)])
                & (C[ago(2)] > C[ago(3)])
                # 4th opens above prior close
                & (O_[ago(0)] > C[ago(1)])
                # 4th closes below 1st open
                & (C[ago(0)] < O_[ago(3)])
            )
            | (
                # If three black
                (color[ago(1)] == -1)
                # Consecutive lower closes
                & (C[ago(1)] < C[ago(2)])
                & (C[ago(2)] < C[ago(3)])
                # 4th opens below prior close
                & (O_[ago(0)] < C[ago(1)])
                # 4th closes above 1st open
                & (C[ago(0)] > O_[ago(3)])
            )
        )
    )
    out[ago(0)] = where(found, color[ago(1)] * 100, 0)


def _detect(ca: CandleArrays, out: np.ndarray, **kwargs: Any) -> None:
    # Lookback: TA_CANDLEAVGPERIOD(Near) + 3
    start_idx = candle_avg_period(CandleSetting.Near) + 3
    if start_idx >= len(out):
        return

    _signals(
        ca.color,
        ca.open,
        ca.close,
        candle_average(ca, CandleSetting.Near, 3, start_idx),
        candle_average(ca, CandleSetting.Near, 2, start_idx),
        out,
        start_idx,
    )


def cdl_3linestrike(
    open_: Series, high: Series, low: Series, close: Series,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Three-Line Strike

    Three same-colored candles with consecutively higher (white) or lower
    (black) closes, each opening within or near the prior real body. The
    fourth candle is the opposite color and engulfs the entire 3-candle
    move (opening beyond the third's close, closing beyond the first's
    open).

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
        open_, high, low, close, _detect, "CDL_3LINESTRIKE",
        scalar=scalar, offset=offset, **kwargs
    )
