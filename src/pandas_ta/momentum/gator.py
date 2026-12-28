# -*- coding: utf-8 -*-
# Adapted from Stock Indicators for .NET (Apache License 2.0), rewritten in Python
# with changes. See THIRD_PARTY_LICENSES.
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.overlap import hl2, smma
from pandas_ta.utils import v_lowerbound, v_pos_default, v_series, v_talib
from pandas_ta.utils._result import finish



def gator(
    high: Series, low: Series, jaw: Int = None, teeth: Int = None,
    lips: Int = None, jaw_shift: Int = None, teeth_shift: Int = None,
    lips_shift: Int = None, talib: bool = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Gator Oscillator

    This indicator, by Bill Williams, shows how far apart the lines of the
    ```alligator``` are. The first column is the distance between the jaw and
    the teeth, the second one is the distance between the teeth and the lips,
    as a negative number.

    Sources:
        * [TA Lib](https://ta-lib.org/functions/gator)
        * [Stock Indicators](https://dotnet.stockindicators.dev/indicators/Gator/)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        jaw (int): Jaw period. Default: ```13```
        teeth (int): Teeth period. Default: ```8```
        lips (int): Lips period. Default: ```5```
        jaw_shift (int): Bars that the jaw is delayed. Default: ```8```
        teeth_shift (int): Bars that the teeth are delayed. Default: ```5```
        lips_shift (int): Bars that the lips are delayed. Default: ```3```
        talib (bool): If installed, use TA Lib. Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns
    """
    # Validate
    jaw = v_pos_default(jaw, 13)
    teeth = v_pos_default(teeth, 8)
    lips = v_pos_default(lips, 5)
    jaw_shift = v_lowerbound(jaw_shift, 0, 8, strict=False)
    teeth_shift = v_lowerbound(teeth_shift, 0, 5, strict=False)
    lips_shift = v_lowerbound(lips_shift, 0, 3, strict=False)
    _length = max(jaw + jaw_shift, teeth + teeth_shift, lips + lips_shift)
    high = v_series(high, _length)
    low = v_series(low, _length)

    if high is None or low is None:
        return

    mode_tal = v_talib(talib)

    # Calculate
    median = hl2(high, low)
    averages = [
        smma(median, length=x, talib=mode_tal) for x in (jaw, teeth, lips)
    ]
    if any(x is None for x in averages):
        return  # Not enough data
    jaw_, teeth_, lips_ = [
        x.shift(shift)
        for x, shift in zip(averages, (jaw_shift, teeth_shift, lips_shift))
    ]

    # Offset, Fill, Name and Category
    _props = f"_{jaw}_{teeth}_{lips}"
    data = {
        f"GATORu{_props}": (jaw_ - teeth_).abs(),
        f"GATORl{_props}": -(teeth_ - lips_).abs()
    }
    return finish(
        data, f"GATOR{_props}", "momentum", high.index, offset, kwargs
    )
