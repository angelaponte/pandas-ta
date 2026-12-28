# -*- coding: utf-8 -*-
from numba import njit
from numpy import full, nan, zeros
from pandas_ta._typing import DictLike, Int
from pandas import concat, DataFrame, Series
from pandas_ta.utils import (
    signals,
    v_drift,
    v_offset,
    v_pos_default,
    v_series
)
from pandas_ta.utils._inputs import skip_missing


@njit(cache=True)
def nb_rsx(x, length):
    """The change, and the size of the change, are both smoothed three times"""
    m = x.size
    k = 3.0 / (length + 2.0)
    # Two averages of each stage, for the change and for the size of it
    change, size = zeros((3, 2)), zeros((3, 2))
    result = full(m, nan)
    for i in range(1, m):
        values = (x[i] - x[i - 1], abs(x[i] - x[i - 1]))
        smooth = [0.0, 0.0]
        for j, stages in enumerate((change, size)):
            value = values[j]
            for stage in stages:
                stage[0] = (1.0 - k) * stage[0] + k * value
                stage[1] = k * stage[0] + (1.0 - k) * stage[1]
                value = 1.5 * stage[0] - 0.5 * stage[1]
            smooth[j] = value
        if i >= length:
            # Without a movement, only the rounding of the price is left
            result[i] = 50.0
            if smooth[1] > 1e-12 * abs(x[i]):
                result[i] = min(max(50 * (smooth[0] / smooth[1] + 1), 0), 100)
    return result


@skip_missing
def rsx(
    close: Series, length: Int = None, drift: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Relative Strength Xtra

    This indicator, by Jurik Research, is an enhanced version of the RSI which
    attemps to reduce noise and provide a clearer, though slightly
    delayed, signal.

    Sources:
        * [jurikres](http://www.jurikres.com/catalog1/ms_rsx.htm)
        * [prorealcode](https://www.prorealcode.com/prorealtime-indicators/jurik-rsx/)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```14```
        drift (int): No effect. Default: ```1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        signal_indicators (bool): Add the columns of ```signals()```, with the
            next arguments. Default: ```False```
        xa (float): Above this value is a signal. Default: ```80```
        xb (float): Below this value is a signal. Default: ```20```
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
    """
    # Validate
    length = v_pos_default(length, 14)
    close = v_series(close, length)

    if close is None:
        return

    drift = v_drift(drift)
    offset = v_offset(offset)

    # Calculate
    rsx = Series(nb_rsx(close.to_numpy(), length), index=close.index)

    # Offset. The signals shift their own result
    unshifted = rsx
    if offset != 0:
        rsx = rsx.shift(offset)

    # Fill
    if "fillna" in kwargs:
        rsx.fillna(kwargs["fillna"], inplace=True)
        unshifted = unshifted.fillna(kwargs["fillna"])

    # Name and Category
    rsx.name = unshifted.name = f"RSX_{length}"
    rsx.category = "momentum"

    signal_indicators = kwargs.pop("signal_indicators", False)
    if not signal_indicators:
        return rsx
    else:
        signalsdf = concat(
            [
                DataFrame({rsx.name: rsx}),
                signals(
                    indicator=unshifted,
                    xa=kwargs.pop("xa", 80),
                    xb=kwargs.pop("xb", 20),
                    xseries=kwargs.pop("xseries", None),
                    xseries_a=kwargs.pop("xseries_a", None),
                    xseries_b=kwargs.pop("xseries_b", None),
                    cross_values=kwargs.pop("cross_values", False),
                    cross_series=kwargs.pop("cross_series", True),
                    offset=offset,
                ),
            ],
            axis=1
        )
        return signalsdf
