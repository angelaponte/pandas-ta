# -*- coding: utf-8 -*-
from pandas import DataFrame, concat, Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.ma import ma
from pandas_ta.utils import (
    signals,
    v_drift,
    v_mamode,
    v_offset,
    v_pos_default,
    v_scalar,
    v_series
)
from pandas_ta.utils._arrays import nb_wilder_rsi



def rsi(
    close: Series, length: Int = None, scalar: IntFloat = None,
    mamode: str = None, talib: bool = None,
    drift: Int = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Relative Strength Index

    This oscillator used to attempts to quantify "velocity" and "magnitude".

    Sources:
        * [tradingview](https://www.tradingview.com/wiki/Relative_Strength_Index_(RSI))

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```14```
        scalar (float): Scalar. Default: ```100```
        mamode (str): See ```help(ta.ma)```. Default: ```"rma"```
        talib (bool): No effect. The results are the ones of TA Lib.
        drift (int): Difference amount. Default: ```1```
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

    Note:
        It is ```50``` until the price changes for the first time, and TA Lib's
        is ```0```.
    """
    # Validate
    length = v_pos_default(length, 14)
    close = v_series(close, length + 1)

    if close is None:
        return

    scalar = v_scalar(scalar, 100)
    mamode = v_mamode(mamode, "rma")
    drift = v_drift(drift)
    offset = v_offset(offset)

    # Calculate
    change = close.diff(drift)
    if mamode == "rma":
        rsi = nb_wilder_rsi(change.to_numpy(), int(length))
        rsi = Series(0.01 * scalar * rsi, index=close.index)
    else:
        # Without TA Lib, whose sums are not exactly zero without any change
        gain = ma(mamode, change.clip(lower=0), length=length, talib=False)
        loss = ma(mamode, -change.clip(upper=0), length=length, talib=False)
        if gain is None or loss is None:
            return  # Not enough data

        total = gain + loss
        rsi = scalar * (gain / total.where(total != 0)).mask(total == 0, 0.5)

    # Offset. The signals shift their own result
    unshifted = rsi
    if offset != 0:
        rsi = rsi.shift(offset)

    # Fill
    if "fillna" in kwargs:
        rsi.fillna(kwargs["fillna"], inplace=True)
        unshifted = unshifted.fillna(kwargs["fillna"])

    # Name and Category
    rsi.name = unshifted.name = f"RSI_{length}"
    rsi.category = "momentum"

    signal_indicators = kwargs.pop("signal_indicators", False)
    if not signal_indicators:
        return rsi
    else:
        signalsdf = concat(
            [
                DataFrame({rsi.name: rsi}),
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
            axis=1,
        )
        return signalsdf
