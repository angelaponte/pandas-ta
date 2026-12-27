# -*- coding: utf-8 -*-
import numpy as np
from pandas import Series

from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_offset, v_pos_default, v_series
from pandas_ta.utils._result import finish
from pandas_ta.utils._windows import finite, rolling_dot


def sinwma(
    close: Series,
    length: Int = None,
    offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Sine Weighted Moving Average

    This indicator is a weighted average using sine cycles where the central
    values have greater weight.

    Sources:
        * A window with the weights of a half sine wave, common in signal processing

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```14```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    length = int(v_pos_default(length, 14))
    close = v_series(close, length)
    if close is None:
        return None
    offset = v_offset(offset)

    # The interior points of a half wave, its two zeros are left out
    half_wave = np.sin(np.linspace(0.0, np.pi, length + 2)[1:-1])
    half_wave /= half_wave.sum()
    average = rolling_dot(finite(close.to_numpy()), half_wave)

    return finish(
        average, f"SINWMA_{length}", "overlap", close.index, offset, kwargs
    )
