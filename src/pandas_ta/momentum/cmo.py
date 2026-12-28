# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.overlap import rma
from pandas_ta.utils import (
    v_drift,
    v_offset,
    v_pos_default,
    v_scalar,
    v_series,
    v_talib
)
from pandas_ta.utils._arrays import divide
from pandas_ta.utils._inputs import has_talib
from pandas_ta.utils._result import finish
from pandas_ta.utils._windows import rolling_sum


def _balance(change: Series, length: Int, wilder: bool) -> Series | None:
    """Rises minus falls relative to their total, from -1 to 1."""
    totals = []
    for part in (change.clip(lower=0), (-change).clip(lower=0)):
        if wilder:
            total = rma(part, length)
            if total is None:
                return None
        else:
            total = rolling_sum(part, length)
        totals.append(total)

    rises, falls = totals
    balance = divide(rises - falls, rises + falls, 0)
    return Series(balance, index=change.index)


def cmo(
    close: Series,
    length: Int = None,
    scalar: IntFloat = None,
    talib: bool = None,
    drift: Int = None,
    offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Chande Momentum Oscillator

    This indicator attempts to capture momentum.

    Sources:
        * Tushar S. Chande and Stanley Kroll, "The New Technical Trader", 1994
        * [tradingtechnologies](https://www.tradingtechnologies.com/help/x-study/technical-indicator-definitions/chande-momentum-oscillator-cmo/)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```14```
        scalar (float): Scalar. Default: ```100```
        talib (bool): If installed, use TA Lib, which smooths like the RSI. If
            ```False```, sums like Chande. Default: ```True```
        drift (int): Difference amount. Default: ```1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column

    Note:
        * Overbought around 50
        * Oversold around -50.
    """
    length = v_pos_default(length, 14)
    close = v_series(close, length + 1)
    if close is None:
        return None

    scalar = v_scalar(scalar, 100)
    drift = v_drift(drift)
    wilder = v_talib(talib)

    if wilder and drift == 1 and has_talib(True, close, period=length):
        from talib import CMO
        result = CMO(close, length) * (scalar / 100)
    else:
        balance = _balance(close.diff(drift), length, wilder)
        if balance is None:
            return None
        result = scalar * balance

    return finish(
        result, f"CMO_{length}", "momentum", close.index, v_offset(offset),
        kwargs
    )
