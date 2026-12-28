# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils._filters import swiss_army_knife
from pandas_ta.utils import v_lowerbound, v_offset, v_series
from pandas_ta.utils._inputs import skip_missing



@skip_missing
def swak_bp(
    close: Series,
    length: Int = None, delta: IntFloat = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Band Pass Filter

    The band pass mode of John Ehlers's Swiss Army Knife Indicator. It keeps
    cycles close to the period and removes shorter ones and the trend.

    Sources:
        * John F Ehlers, "Swiss Army Knife Indicator", Technical Analysis of Stocks & Commodities, January 2006
        * [TA Lib](https://ta-lib.org)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        delta (float): Half of the bandwidth as a fraction of the period,
            from ```0.05``` to ```0.5```. Default: ```0.1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_lowerbound(length, 4, 20)
    close = v_series(close, 1)

    if close is None:
        return

    delta = v_lowerbound(delta, 0.05, 0.1, strict=False)
    if delta > 0.5:
        delta = 0.1
    offset = v_offset(offset)

    # Calculate
    result = swiss_army_knife(close.to_numpy(), "bp", length, delta)
    swak_bp = Series(result, index=close.index)

    # Offset
    if offset != 0:
        swak_bp = swak_bp.shift(offset)

    # Fill
    if "fillna" in kwargs:
        swak_bp.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    swak_bp.name = f"SWAKBP_{length}_{delta}"
    swak_bp.category = "cycle"

    return swak_bp
