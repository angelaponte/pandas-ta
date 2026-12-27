# -*- coding: utf-8 -*-
# Adapted from Stock Indicators for .NET (Apache License 2.0), rewritten in Python
# with changes. See THIRD_PARTY_LICENSES.
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_lowerbound, v_pos_default, v_series
from pandas_ta.utils._result import finish, seeded_ewm



def pmo(
    close: Series, length: Int = None, smooth: Int = None, signal: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Price Momentum Oscillator

    This indicator, by Carl Swenlin, is the rate of change of one bar,
    smoothed twice, and a signal line.

    Sources:
        * [stockcharts](https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-indicators/decisionpoint-price-momentum-oscillator-pmo)
        * [Stock Indicators](https://dotnet.stockindicators.dev/indicators/Pmo/)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Period of the first smoothing. Default: ```35```
        smooth (int): Period of the second smoothing. Default: ```20```
        signal (int): Period of the signal line. Default: ```10```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns
    """
    # Validate
    length = v_lowerbound(length, 1, 35)
    smooth = v_lowerbound(smooth, 1, 20)
    signal = v_pos_default(signal, 10)
    close = v_series(close, length + smooth + signal - 1)

    if close is None:
        return

    # Calculate. The smoothing constants are 2 / n and not 2 / (n + 1)
    roc = 100 * (close / close.shift(1) - 1)
    pmo = seeded_ewm(10 * seeded_ewm(roc, length, 2 / length), smooth, 2 / smooth)
    average = seeded_ewm(pmo, signal, 2 / (signal + 1))

    # Offset, Fill, Name and Category
    _props = f"_{length}_{smooth}_{signal}"
    data = {f"PMO{_props}": pmo, f"PMOs{_props}": average}
    return finish(data, f"PMO{_props}", "momentum", close.index, offset, kwargs)
