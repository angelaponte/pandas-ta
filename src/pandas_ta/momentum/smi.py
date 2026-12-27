# -*- coding: utf-8 -*-
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import v_offset, v_pos_default, v_scalar, v_series
from pandas_ta.utils._result import finish
from .tsi import tsi


def smi(
    close: Series,
    fast: Int = None,
    slow: Int = None,
    signal: Int = None,
    scalar: IntFloat = None,
    offset: Int = None,
    **kwargs: DictLike
) -> DataFrame:
    """SMI Ergodic Indicator

    This indicator, by William Blau, is the same as the TSI except the SMI
    includes a signal line. A trend is considered bullish when crossing above
    zero and bearish when crossing below zero. This implementation includes
    both the SMI Ergodic Indicator and SMI Ergodic Oscillator.

    Sources:
        * William Blau, "Momentum, Direction, and Divergence", 1995
        * [motivewave](https://www.motivewave.com/studies/smi_ergodic_indicator.htm)

    Parameters:
        close (pd.Series): ```close``` Series
        fast (int): The short period. Default: ```5```
        slow (int): The long period. Default: ```20```
        signal (int): Signal period. Default: ```5```
        scalar (float): Scalar. Default: ```1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns
    """
    fast, slow = sorted((v_pos_default(fast, 5), v_pos_default(slow, 20)))
    signal = v_pos_default(signal, 5)
    scalar = v_scalar(scalar, 1)
    close = v_series(close, slow + signal + 1)
    if close is None:
        return None

    strength = tsi(close, fast=fast, slow=slow, signal=signal, scalar=scalar)
    if strength is None:
        return None
    ergodic, trigger = strength.iloc[:, 0], strength.iloc[:, 1]
    if trigger.isna().all():
        return None

    suffix = f"_{fast}_{slow}_{signal}_{scalar}"
    columns = {
        f"SMI{suffix}": ergodic,
        f"SMIs{suffix}": trigger,
        f"SMIo{suffix}": ergodic - trigger,
    }
    return finish(
        columns, f"SMI{suffix}", "momentum", close.index, v_offset(offset),
        kwargs
    )
