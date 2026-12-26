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
def _detect_nb(color, O_, C, near_3, near_2, out, start_idx):
    for i in range(start_idx, len(out)):
        if (
            # Three candles with same color
            color[i - 3] == color[i - 2]
            and color[i - 2] == color[i - 1]
            # 4th opposite color
            and color[i] == -color[i - 1]
            # 2nd opens within/near 1st real body
            and O_[i - 2] >= min(O_[i - 3], C[i - 3]) - near_3[i]
            and O_[i - 2] <= max(O_[i - 3], C[i - 3]) + near_3[i]
            # 3rd opens within/near 2nd real body
            and O_[i - 1] >= min(O_[i - 2], C[i - 2]) - near_2[i]
            and O_[i - 1] <= max(O_[i - 2], C[i - 2]) + near_2[i]
            and (
                (
                    # If three white
                    color[i - 1] == 1
                    # Consecutive higher closes
                    and C[i - 1] > C[i - 2]
                    and C[i - 2] > C[i - 3]
                    # 4th opens above prior close
                    and O_[i] > C[i - 1]
                    # 4th closes below 1st open
                    and C[i] < O_[i - 3]
                )
                or (
                    # If three black
                    color[i - 1] == -1
                    # Consecutive lower closes
                    and C[i - 1] < C[i - 2]
                    and C[i - 2] < C[i - 3]
                    # 4th opens below prior close
                    and O_[i] < C[i - 1]
                    # 4th closes above 1st open
                    and C[i] > O_[i - 3]
                )
            )
        ):
            out[i] = color[i - 1] * 100


def _detect(ca: CandleArrays, out: np.ndarray, **kwargs: Any) -> None:
    # Lookback: TA_CANDLEAVGPERIOD(Near) + 3
    start_idx = candle_avg_period(CandleSetting.Near) + 3
    if start_idx >= len(out):
        return

    _detect_nb(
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
