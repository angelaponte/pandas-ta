# -*- coding: utf-8 -*-
"""Shapes of candles, and the trends of their parts."""
from numpy import abs as np_abs
from numpy import isnan, maximum, minimum, nan, select, sign, where
from pandas import DataFrame, Series

from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import v_lowerbound, v_pos_default
from pandas_ta.utils._arrays import (
    deviation, divide, shift, sma, total, v_arrays
)
from pandas_ta.utils._result import finish

__all__ = [
    "cdl_long_row", "cdl_outside", "cdl_stomach", "fuzzy_candles",
    "shadow_trends"
]


def cdl_long_row(
    open_: Series, close: Series, count: Int = None, length: Int = None,
    factor: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Long Candles in a Row

    Several candles of the same color in a row, each with a body larger than
    the average of the bodies before it: a strong move. 100 if they are white,
    -100 if they are black, else 0.

    See Also:
        ```cdl_pattern```

    Parameters:
        open_ (pd.Series): ```open``` Series
        close (pd.Series): ```close``` Series
        count (int): Number of long candles. Default: ```3```
        length (int): The period of the average body. Default: ```20```
        factor (float): A long body is larger than this many average bodies.
            Default: ```1.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    count = int(v_lowerbound(count, 1, 3, strict=False))
    length = int(v_lowerbound(length, 1, 20, strict=False))
    factor = float(v_pos_default(factor, 1.0))
    arrays = v_arrays(length + count, open_, close)
    if arrays is None:
        return

    # Calculate
    move = arrays[1] - arrays[0]
    body = np_abs(move)
    average = shift(sma(body, length))
    # Equal bodies are not long, whatever their rounding errors are
    long = body > (1 + 1e-9) * factor * average
    color = where(long, sign(move), 0.0)
    color[isnan(body) | isnan(average)] = nan
    row = total(color, count)
    result = select([row == count, row == -count], [100.0, -100.0], 0.0)
    result[isnan(row)] = nan

    # Offset, Fill, Name and Category
    return finish(
        result, f"CDL_LONG_ROW_{count}_{length}", "candle", open_.index,
        offset, kwargs
    )


def cdl_outside(
    open_: Series, high: Series, low: Series, close: Series,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Outside Bar

    A bar with a higher high and a lower low than the bar before. 100 if it is
    white, -100 if it is black, else 0.

    See Also:
        ```cdl_inside```

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    arrays = v_arrays(2, open_, high, low, close)
    if arrays is None:
        return
    open_a, high_a, low_a, close_a = arrays

    # Calculate
    high1, low1 = shift(high_a), shift(low_a)
    outside = (high_a > high1) & (low_a < low1)
    result = where(outside, 100 * sign(close_a - open_a), 0.0)
    result[isnan(open_a + high_a + low_a + close_a + high1 + low1)] = nan

    # Offset, Fill, Name and Category
    return finish(
        result, "CDL_OUTSIDE", "candle", open_.index, offset, kwargs
    )


def cdl_stomach(
    open_: Series, close: Series, length: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Above and Below the Stomach

    After a black candle in falling prices, a white one that opens and closes
    above the middle of its body: 100 (above the stomach). The mirror image
    after rising prices is -100 (below the stomach), else 0.

    Sources:
        * Thomas N. Bulkowski, "Encyclopedia of Candlestick Charts", 2008

    Parameters:
        open_ (pd.Series): ```open``` Series
        close (pd.Series): ```close``` Series
        length (int): The period of the average that shows the direction of
            the prices. Default: ```10```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = int(v_lowerbound(length, 1, 10, strict=False))
    arrays = v_arrays(length + 1, open_, close)
    if arrays is None:
        return
    open_a, close_a = arrays

    # Calculate
    open1, close1 = shift(open_a), shift(close_a)
    average = shift(sma(close_a, length))
    middle = (open1 + close1) / 2
    above = (
        (close1 < open1) & (close1 < average) & (close_a > open_a)
        & (open_a >= middle) & (close_a >= middle)
    )
    below = (
        (close1 > open1) & (close1 > average) & (close_a < open_a)
        & (open_a <= middle) & (close_a <= middle)
    )
    result = select([above, below], [100.0, -100.0], 0.0)
    result[isnan(open_a + close_a + middle + average)] = nan

    # Offset, Fill, Name and Category
    return finish(
        result, f"CDL_STOMACH_{length}", "candle", open_.index, offset,
        kwargs
    )


def fuzzy_candles(
    open_: Series, high: Series, low: Series, close: Series,
    length: Int = None, low_std: IntFloat = None, high_std: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Fuzzy Candles

    Describes a candle in words, as numbers: its color, and how large its
    range, body and wicks are compared with the last bars. The sizes are 0
    (none), 1 (small), 2 (medium), 3 (large) and 4 (very large).

    Sources:
        * Own definition, after the fuzzy sets of Lotfi A. Zadeh

    See Also:
        ```candle_shape```

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period, at least 2. Default: ```20```
        low_std (float): Standard deviations from the mean up to which a size
            is medium. Default: ```0.5```
        high_std (float): Standard deviations above the mean up to which a
            size is large, more than low_std. Default: ```1.5```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 5 columns: color (1 white, -1 black, 0 equal), and the
            sizes of the range, body, upper wick and lower wick
    """
    # Validate
    length = int(v_lowerbound(length, 2, 20, strict=False))
    low_std = float(v_pos_default(low_std, 0.5))
    high_std = float(v_pos_default(high_std, 1.5))
    if not high_std > low_std:
        low_std, high_std = 0.5, 1.5
    arrays = v_arrays(length, open_, high, low, close)
    if arrays is None:
        return
    open_a, high_a, low_a, close_a = arrays

    # Calculate
    span = high_a - low_a
    parts = (
        np_abs(close_a - open_a),
        high_a - maximum(open_a, close_a),
        minimum(open_a, close_a) - low_a,
    )
    missing = isnan(open_a + high_a + low_a + close_a)
    color = sign(close_a - open_a)
    color[missing] = nan
    sizes = []
    for x in (span, *(divide(part, span, 0.0) for part in parts)):
        x = where(missing, nan, x)
        sizes.append(_size_class(x, length, low_std, high_std))

    # Offset, Fill, Name and Category
    _props = f"_{length}"
    data = {
        f"FUZZYd{_props}": color,
        f"FUZZYr{_props}": sizes[0],
        f"FUZZYb{_props}": sizes[1],
        f"FUZZYu{_props}": sizes[2],
        f"FUZZYl{_props}": sizes[3],
    }
    return finish(
        data, f"FUZZY{_props}", "candle", open_.index, offset, kwargs
    )


def _size_class(x, length, low_std, high_std):
    """0 to 4: how large the values are, compared with their window."""
    mean = sma(x, length)
    std = deviation(x, length)
    # Equal values can leave a tiny deviation, which is only rounding.
    equal = std < 1e-9 * mean
    distance = where(equal, 0.0, x - mean)
    std = where(equal, 0.0, std)
    return select(
        [
            isnan(distance), x == 0, distance < -low_std * std,
            distance <= low_std * std, distance <= high_std * std
        ],
        [nan, 0.0, 1.0, 2.0, 3.0], 4.0
    )


def shadow_trends(
    open_: Series, high: Series, low: Series, close: Series,
    length: Int = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Shadow Trends

    The averages of the upper and of the lower wicks. Long upper wicks show
    that sellers push the prices back, long lower wicks that buyers do.

    Sources:
        * Tushar S. Chande and Stanley Kroll, "The New Technical Trader", 1994

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```14```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: average upper wick, average lower wick
    """
    # Validate
    length = int(v_lowerbound(length, 1, 14, strict=False))
    arrays = v_arrays(length, open_, high, low, close)
    if arrays is None:
        return
    open_a, high_a, low_a, close_a = arrays

    # Calculate
    upper = high_a - maximum(open_a, close_a)
    lower = minimum(open_a, close_a) - low_a
    missing = isnan(upper + lower)
    upper[missing] = nan
    lower[missing] = nan

    # Offset, Fill, Name and Category
    data = {
        f"SHADOWu_{length}": sma(upper, length),
        f"SHADOWl_{length}": sma(lower, length),
    }
    return finish(
        data, f"SHADOW_{length}", "candle", open_.index, offset, kwargs
    )
