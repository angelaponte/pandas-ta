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
from pandas_ta.utils import v_lowerbound



@njit(cache=True)
def _detect_nb(color, real_body, open_, high, close, body_long_1, out, start_idx, penetration):
    for i in range(start_idx, len(out)):
        if (
            color[i - 1] == 1  # 1st: white
            and real_body[i - 1] > body_long_1[i]  # long
            and color[i] == -1  # 2nd: black
            and open_[i] > high[i - 1]  # open above prior high
            and close[i] > open_[i - 1]  # close within prior body
            and close[i] < close[i - 1] - real_body[i - 1] * penetration
        ):
            out[i] = -100


def _detect(ca: CandleArrays, out: np.ndarray, **kwargs: Any) -> None:
    penetration = kwargs["penetration"]

    # Lookback: TA_CANDLEAVGPERIOD(BodyLong) + 1
    start_idx = candle_avg_period(CandleSetting.BodyLong) + 1
    if start_idx >= len(out):
        return

    _detect_nb(
        ca.color,
        ca.real_body,
        ca.open,
        ca.high,
        ca.close,
        candle_average(ca, CandleSetting.BodyLong, 1, start_idx),
        out,
        start_idx,
        penetration,
    )


def cdl_darkcloudcover(
    open_: Series, high: Series, low: Series, close: Series,
    penetration: IntFloat = None,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Dark Cloud Cover

    A long white candle, then a black candle that opens above the first one's
    high and closes well within its body.

    Sources:
        * [TA Lib](https://ta-lib.org)

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        penetration (float): How far, as a fraction of the first body, the
            last candle must close into it. Default: ```0.5```
        scalar (float): Scalar. Default: ```100```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): Replaces ```na```'s with ```value```.

    Returns:
        (pd.Series): -100 (bearish) or 0.
    """
    penetration = v_lowerbound(penetration, 0, 0.5, strict=False)
    return run_pattern(
        open_, high, low, close, _detect, "CDL_DARKCLOUDCOVER",
        scalar=scalar, offset=offset, penetration=penetration, **kwargs
    )
