# -*- coding: utf-8 -*-
from numpy import isnan
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.overlap import swma
from pandas_ta.utils import (
    v_bool,
    v_offset,
    v_pos_default,
    v_series
)
from pandas_ta.utils._arrays import divide
from pandas_ta.utils._windows import rolling_sum



def rvgi(
    open_: Series, high: Series, low: Series, close: Series,
    length: Int = None, swma_length: Int = None, offset: Int = None,
    *, histogram: bool = None, **kwargs: DictLike
) -> DataFrame:
    """Relative Vigor Index

    This indicator attempts to quantify the strength of a trend relative to
    its trading range.

    Sources:
        * [investopedia](https://www.investopedia.com/terms/r/relative_vigor_index.asp)

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```14```
        swma_length (int): SWMA period. Default: ```4```
        histogram (bool): Include the difference of the lines.
            Default: ```False```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns, or 3 with the histogram
    """
    # Validate
    length = v_pos_default(length, 14)
    swma_length = v_pos_default(swma_length, 4)
    _length = length + swma_length - 1
    open_ = v_series(open_, _length)
    high = v_series(high, _length)
    low = v_series(low, _length)
    close = v_series(close, _length)

    if open_ is None or high is None or low is None or close is None:
        return

    histogram = v_bool(histogram, False)
    offset = v_offset(offset)

    # Calculate
    numerator = rolling_sum(swma(close - open_, length=swma_length), length)
    denominator = rolling_sum(swma(high - low, length=swma_length), length)
    # Without a range there is no direction either
    rvgi = Series(divide(numerator, denominator, 0), index=close.index)
    signal = swma(rvgi, length=swma_length)

    if all(isnan(signal.to_numpy())):
        return  # Emergency Break

    rvgi_h = rvgi - signal

    # Offset
    if offset != 0:
        rvgi = rvgi.shift(offset)
        signal = signal.shift(offset)
        rvgi_h = rvgi_h.shift(offset)

    # Fill
    if "fillna" in kwargs:
        rvgi.fillna(kwargs["fillna"], inplace=True)
        signal.fillna(kwargs["fillna"], inplace=True)
        rvgi_h.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    rvgi.name = f"RVGI_{length}_{swma_length}"
    signal.name = f"RVGIs_{length}_{swma_length}"
    rvgi.category = signal.category = "momentum"

    data = {rvgi.name: rvgi, signal.name: signal}
    if histogram:
        data = {f"RVGIh_{length}_{swma_length}": rvgi_h, **data}
    df = DataFrame(data, index=close.index)
    df.name = f"RVGI_{length}_{swma_length}"
    df.category = rvgi.category

    return df
