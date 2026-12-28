# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.momentum import roc
from pandas_ta.utils import (
    v_bool,
    v_offset,
    v_pos_default,
    v_series
)
from pandas_ta.utils._inputs import skip_missing



@skip_missing
def nvi(
    close: Series, volume: Series,
    length: Int = None, initial: IntFloat = None, offset: Int = None,
    *, compound: bool = None, **kwargs: DictLike
) -> Series:
    """Negative Volume Index

    This indicator attempts to identify where smart money is active.

    Sources:
        * [motivewave](https://www.motivewave.com/studies/negative_volume_index.htm)
        * [stockcharts](https://stockcharts.com/school/doku.php?id=chart_school:technical_indicators:negative_volume_inde)

    Parameters:
        close (pd.Series): ```close``` Series
        volume (pd.Series): ```volume``` Series
        length (int): The period. Default: ```1```
        initial (float): Initial value. Default: ```1000```
        compound (bool): Multiply by the changes of the price, like
            ```pvi```, instead of adding them as percentages.
            Default: ```False```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column

    Note:
        Commonly paired with [pvi](volume.md/#src.pandas_ta.volume.pvi.pvi)
    """
    # Validate
    length = v_pos_default(length, 1)
    close = v_series(close, length + 1)
    volume = v_series(volume, length + 1)

    if close is None or volume is None:
        return

    initial = v_pos_default(initial, 1000)
    compound = v_bool(compound, False)
    offset = v_offset(offset)

    # Calculate
    # Only the changes on the bars with less volume than before. Without a price
    # there is no change
    counts = (volume.diff() < 0) & (close != 0)
    change = roc(close=close, length=length).where(counts, 0.0).fillna(0.0)
    if compound:
        nvi = initial * (1 + 0.01 * change).cumprod()
    else:
        change.iloc[0] = initial
        nvi = change.cumsum()

    # Offset
    if offset != 0:
        nvi = nvi.shift(offset)

    # Fill
    if "fillna" in kwargs:
        nvi.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    nvi.name = f"NVI_{length}"
    nvi.category = "volume"

    return nvi
