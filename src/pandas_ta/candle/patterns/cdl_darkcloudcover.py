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
from pandas_ta.utils import v_lowerbound



def _signals(color, real_body, open_, high, close, body_long_1, out, start_idx, penetration):
    ago = candles_ago(start_idx, len(out))
    found = (
        (color[ago(1)] == 1)  # 1st: white
        & (real_body[ago(1)] > body_long_1[ago(0)])  # long
        & (color[ago(0)] == -1)  # 2nd: black
        & (open_[ago(0)] > high[ago(1)])  # open above prior high
        & (close[ago(0)] > open_[ago(1)])  # close within prior body
        & (close[ago(0)] < close[ago(1)] - real_body[ago(1)] * penetration)
    )
    out[ago(0)] = where(found, -100, 0)


def _detect(ca: CandleArrays, out: np.ndarray, **kwargs: Any) -> None:
    penetration = kwargs["penetration"]

    # Lookback: TA_CANDLEAVGPERIOD(BodyLong) + 1
    start_idx = candle_avg_period(CandleSetting.BodyLong) + 1
    if start_idx >= len(out):
        return

    _signals(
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
