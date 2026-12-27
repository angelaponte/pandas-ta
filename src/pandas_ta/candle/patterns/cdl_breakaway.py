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



def _signals(color, real_body, O_, H, L, C, body_hi, body_lo, body_long_4, out, start_idx):
    ago = candles_ago(start_idx, len(out))
    found = (
        # 1st: long body
        (real_body[ago(4)] > body_long_4[ago(0)])
        # 1st, 2nd, 4th same color; 5th opposite
        & (color[ago(4)] == color[ago(3)])
        & (color[ago(3)] == color[ago(1)])
        & (color[ago(1)] == -color[ago(0)])
        & (
            (
                # When 1st is black:
                (color[ago(4)] == -1)
                # 2nd gaps down
                & (body_hi[ago(3)] < body_lo[ago(4)])
                # 3rd has lower high and low than 2nd
                & (H[ago(2)] < H[ago(3)])
                & (L[ago(2)] < L[ago(3)])
                # 4th has lower high and low than 3rd
                & (H[ago(1)] < H[ago(2)])
                & (L[ago(1)] < L[ago(2)])
                # 5th closes inside the gap
                & (C[ago(0)] > O_[ago(3)])
                & (C[ago(0)] < C[ago(4)])
            )
            | (
                # When 1st is white:
                (color[ago(4)] == 1)
                # 2nd gaps up
                & (body_lo[ago(3)] > body_hi[ago(4)])
                # 3rd has higher high and low than 2nd
                & (H[ago(2)] > H[ago(3)])
                & (L[ago(2)] > L[ago(3)])
                # 4th has higher high and low than 3rd
                & (H[ago(1)] > H[ago(2)])
                & (L[ago(1)] > L[ago(2)])
                # 5th closes inside the gap
                & (C[ago(0)] < O_[ago(3)])
                & (C[ago(0)] > C[ago(4)])
            )
        )
    )
    out[ago(0)] = where(found, color[ago(0)] * 100, 0)


def _detect(ca: CandleArrays, out: np.ndarray, **kwargs: Any) -> None:
    # Lookback: TA_CANDLEAVGPERIOD(BodyLong) + 4
    start_idx = candle_avg_period(CandleSetting.BodyLong) + 4
    if start_idx >= len(out):
        return

    _signals(
        ca.color,
        ca.real_body,
        ca.open,
        ca.high,
        ca.low,
        ca.close,
        ca.body_high,
        ca.body_low,
        candle_average(ca, CandleSetting.BodyLong, 4, start_idx),
        out,
        start_idx,
    )


def cdl_breakaway(
    open_: Series, high: Series, low: Series, close: Series,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Breakaway

    A 5-candle reversal pattern. Bullish breakaway begins with a long
    bearish candle, followed by a bearish candle that gaps down, a candle of
    either color and another bearish one, with successively lower
    highs and lows, then a bullish candle that
    closes inside the initial gap. Bearish breakaway is the mirror.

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
        open_, high, low, close, _detect, "CDL_BREAKAWAY",
        scalar=scalar, offset=offset, **kwargs
    )
