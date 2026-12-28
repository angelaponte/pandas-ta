# -*- coding: utf-8 -*-
from pandas import DataFrame, Series

from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.ma import ma
from pandas_ta.utils import (
    v_bool, v_drift, v_mamode, v_offset, v_pos_default, v_series
)
from pandas_ta.utils._result import finish


def thermo(
    high: Series,
    low: Series,
    length: Int = None,
    long: IntFloat = None,
    short: IntFloat = None,
    mamode: str = None,
    asint: bool = None,
    drift: Int = None,
    offset: Int = None,
    **kwargs: DictLike
) -> DataFrame:
    """Elders Thermometer

    This indicator, by Dr Alexander Elder, attempts to quantify volatility.

    Sources:
        * Alexander Elder, "Come Into My Trading Room", 2002
        * [motivewave](https://www.motivewave.com/studies/elders_thermometer.htm)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        length (int): The period. Default: ```20```
        long (float): Buy factor. Default: ```2```
        short (float): Sell factor. Default: ```0.5```
        mamode (str): See ```help(ta.ma)```. Default: ```"ema"```
        asint (bool): Returns as int. Default: ```True```
        drift (int): Difference amount. Default: ```1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 4 columns
    """
    length = v_pos_default(length, 20)
    long = v_pos_default(long, 2)
    short = v_pos_default(short, 0.5)
    mamode = v_mamode(mamode, "ema")
    asint = v_bool(asint, True)
    drift = v_drift(drift)
    high = v_series(high, length + 1)
    low = v_series(low, length + 1)
    if high is None or low is None:
        return None

    high_reach = high.diff(drift).abs()
    low_reach = low.diff(drift).abs()
    # Only a low reach that is known to be larger replaces the high reach, so
    # a missing low reach is ignored and a missing high reach stays missing
    reach = high_reach.mask(low_reach > high_reach, low_reach)

    average = ma(mamode, reach, length=length)
    if average is None:
        return None

    calm = reach < average * long
    hot = reach > average * short
    if asint:
        calm, hot = calm.astype("int64"), hot.astype("int64")

    suffix = f"_{length}_{long}_{short}"
    columns = {
        f"THERMO{suffix}": reach,
        f"THERMOma{suffix}": average,
        f"THERMOl{suffix}": calm,
        f"THERMOs{suffix}": hot,
    }
    return finish(
        columns, f"THERMO{suffix}", "volatility", high.index,
        v_offset(offset), kwargs
    )
