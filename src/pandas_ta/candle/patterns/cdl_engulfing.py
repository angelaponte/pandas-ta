# -*- coding: utf-8 -*-
import numpy as np
from numpy import where
from pandas import Series
from pandas_ta._typing import Any, DictLike, Int, IntFloat
from pandas_ta.candle.patterns._math import (
    CandleArrays,
    candles_ago,
    run_pattern,
)



def _signals(color, open_, close, out, start_idx):
    ago = candles_ago(start_idx, len(out))
    O, C, O1, C1 = open_[ago(0)], close[ago(0)], open_[ago(1)], close[ago(1)]
    bullish = (
        (color[ago(0)] == 1)
        & (color[ago(1)] == -1)
        & (((C >= O1) & (O < C1)) | ((C > O1) & (O <= C1)))
    )
    bearish = (
        (color[ago(0)] == -1)
        & (color[ago(1)] == 1)
        & (((O >= C1) & (C < O1)) | ((O > C1) & (C <= O1)))
    )
    size = where((O != C1) & (C != O1), 100, 80)
    out[ago(0)] = where(bullish | bearish, color[ago(0)] * size, 0)


def _detect(ca: CandleArrays, out: np.ndarray, **kwargs: Any) -> None:
    # Lookback: 2 (no candle settings needed)
    start_idx = 2
    if start_idx >= len(out):
        return

    _signals(ca.color, ca.open, ca.close, out, start_idx)


def cdl_engulfing(
    open_: Series, high: Series, low: Series, close: Series,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Engulfing

    A candle whose real body engulfs the previous one's of the opposite
    color. The second candle's color gives the direction.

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
        (pd.Series): 100 (bullish) / -100 (bearish) / 0; 80 / -80 when one end
            of the two real bodies is equal.
    """
    return run_pattern(
        open_, high, low, close, _detect, "CDL_ENGULFING",
        scalar=scalar, offset=offset, **kwargs
    )
