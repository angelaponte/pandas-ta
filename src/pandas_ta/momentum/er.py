# -*- coding: utf-8 -*-
from pandas import DataFrame, concat, Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import (
    signals,
    v_drift,
    v_offset,
    v_pos_default,
    v_series
)
from pandas_ta.utils._arrays import divide
from pandas_ta.utils._windows import rolling_sum



def er(
    close: Series, length: Int = None, drift: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Efficiency Ratio

    This indicator, by Perry J. Kaufman, attempts to identify market noise
    or volatility.

    Sources:
        * "New Trading Systems and Methods", Perry J. Kaufman
        * [tc2000](https://help.tc2000.com/m/69404/l/749623-kaufman-efficiency-ratio)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```10```
        drift (int): Difference amount. Default: ```1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        signal_indicators (bool): Add the columns of ```signals()```, with the
            next arguments. Default: ```False```
        xa (float): Above this value is a signal. Default: ```0.8```
        xb (float): Below this value is a signal. Default: ```0.2```
        xseries (pd.Series): Compare with another Series.
        xseries_a (pd.Series): Compare with it for crossing above.
        xseries_b (pd.Series): Compare with it for crossing below.
        cross_values (bool): Only the bars that cross a value.
            Default: ```False```
        cross_series (bool): Only the bars that cross a Series.
            Default: ```True```
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column, or a DataFrame with ```signal_indicators```

    Note:
        It is calculated by dividing the net change in price movement over
        ```n``` periods by the sum of the absolute net changes over the
        same ```n``` periods.
    """
    # Validate
    length = v_pos_default(length, 10)
    close = v_series(close, length + 1)

    if close is None:
        return

    drift = v_drift(drift)
    offset = v_offset(offset)

    # Calculate
    movement = close.diff(length).abs()
    path = rolling_sum(close.diff(drift).abs(), length)
    # Without any movement there is no direction either
    er = Series(divide(movement, path, 0), index=close.index)
    # Offset. The signals shift their own result
    unshifted = er
    if offset != 0:
        er = er.shift(offset)

    # Fill
    if "fillna" in kwargs:
        er.fillna(kwargs["fillna"], inplace=True)
        unshifted = unshifted.fillna(kwargs["fillna"])

    # Name and Category
    er.name = unshifted.name = f"ER_{length}"
    er.category = "momentum"

    signal_indicators = kwargs.pop("signal_indicators", False)
    if not signal_indicators:
        return er
    else:
        signalsdf = concat(
            [
                DataFrame({er.name: er}),
                signals(
                    indicator=unshifted,
                    xa=kwargs.pop("xa", 0.8),
                    xb=kwargs.pop("xb", 0.2),
                    xseries=kwargs.pop("xseries", None),
                    xseries_a=kwargs.pop("xseries_a", None),
                    xseries_b=kwargs.pop("xseries_b", None),
                    cross_values=kwargs.pop("cross_values", False),
                    cross_series=kwargs.pop("cross_series", True),
                    offset=offset,
                ),
            ],
            axis=1,
        )
        return signalsdf
