# -*- coding: utf-8 -*-
# Adapted from Stock Indicators for .NET (Apache License 2.0), rewritten in Python
# with changes. See THIRD_PARTY_LICENSES.
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_pos_default
from pandas_ta.utils._result import finish



def fcb(
    high: Series, low: Series, length: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Fractal Chaos Bands

    A channel between the last high and the last low of ```fractal```.

    Sources:
        * [Stock Indicators](https://dotnet.stockindicators.dev/indicators/Fcb/)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        length (int): Number of bars before and after a fractal.
            Default: ```2```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns
    """
    from pandas_ta.trend.fractal import fractal  # Trend uses volatility

    # Validate
    length = v_pos_default(length, 2)
    pivots = fractal(high, low, left=length, right=length)

    if pivots is None:
        return

    # Calculate
    pivots = pivots.ffill()

    # Offset, Fill, Name and Category
    data = {
        f"FCBl_{length}": pivots.iloc[:, 1], f"FCBu_{length}": pivots.iloc[:, 0]
    }
    return finish(
        data, f"FCB_{length}", "volatility", pivots.index, offset, kwargs
    )
