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



def _signals(real_body, color, close, body_hi, body_lo, body_long_2, body_doji_1, body_short_0, out, start_idx, penetration):
    ago = candles_ago(start_idx, len(out))
    found = (
        # 1st: long black
        (real_body[ago(2)] > body_long_2[ago(0)])
        & (color[ago(2)] == -1)
        # 2nd: doji gapping down
        & (real_body[ago(1)] <= body_doji_1[ago(0)])
        & (body_hi[ago(1)] < body_lo[ago(2)])
        # 3rd: longer than short, white, closing well within 1st rb
        & (real_body[ago(0)] > body_short_0[ago(0)])
        & (color[ago(0)] == 1)
        & (close[ago(0)] > close[ago(2)] + real_body[ago(2)] * penetration)
    )
    out[ago(0)] = where(found, 100, 0)


def _detect(ca: CandleArrays, out: np.ndarray, **kwargs: Any) -> None:
    penetration = kwargs["penetration"]

    # Lookback: max(BodyDoji, BodyLong, BodyShort) + 2
    start_idx = max(candle_avg_period(s) for s in (CandleSetting.BodyDoji, CandleSetting.BodyLong, CandleSetting.BodyShort)) + 2
    if start_idx >= len(out):
        return

    _signals(
        ca.real_body,
        ca.color,
        ca.close,
        ca.body_high,
        ca.body_low,
        candle_average(ca, CandleSetting.BodyLong, 2, start_idx),
        candle_average(ca, CandleSetting.BodyDoji, 1, start_idx),
        candle_average(ca, CandleSetting.BodyShort, 0, start_idx),
        out,
        start_idx,
        penetration,
    )


def cdl_morningdojistar(
    open_: Series, high: Series, low: Series, close: Series,
    penetration: IntFloat = None,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Morning Doji Star

    A long black candle, a doji whose body gaps down, then a white candle that
    closes well within the first body.

    Sources:
        * [TA Lib](https://ta-lib.org)

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        penetration (float): How far, as a fraction of the first body, the
            last candle must close into it. Default: ```0.3```
        scalar (float): Scalar. Default: ```100```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): Replaces ```na```'s with ```value```.

    Returns:
        (pd.Series): 100 (bullish) or 0.
    """
    penetration = v_lowerbound(penetration, 0, 0.3, strict=False)
    return run_pattern(
        open_, high, low, close, _detect, "CDL_MORNINGDOJISTAR",
        scalar=scalar, offset=offset, penetration=penetration, **kwargs
    )
