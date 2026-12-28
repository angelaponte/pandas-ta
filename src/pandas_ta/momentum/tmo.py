# -*- coding: utf-8 -*-
from numpy import zeros
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.ma import ma
from pandas_ta.utils import (
    sum_signed_rolling_deltas,
    v_bool,
    v_mamode,
    v_offset,
    v_pos_default,
    v_series
)
from pandas_ta.utils._inputs import skip_missing
from pandas_ta.utils._result import finish


@skip_missing
def tmo(
    open_: Series,
    close: Series,
    tmo_length: Int = None,
    calc_length: Int = None,
    smooth_length: Int = None,
    momentum: bool = None,
    normalize: bool = None,
    exclusive: bool = None,
    mamode: str = None,
    offset: Int = None,
    **kwargs: DictLike
) -> DataFrame:
    """True Momentum Oscillator

    This indicator attempts to quantify momentum.

    Sources:
        * The thinkorswim study "TMO True Momentum Oscillator" by Mobius, 2018

    Parameters:
        open_ (pd.Series): ```open``` Series
        close (pd.Series): ```close``` Series
        tmo_length (int): TMO period. Default: ```14```
        calc_length (int): Initial MA period. Default: ```5```
        smooth_length (int): Main and smooth signal MA period. Default: ```3```
        mamode (str): See ```help(ta.ma)```. Default: ```"ema"```
        momentum (bool): Compute main and smooth momentum. Default: ```False```
        normalize (bool): No effect. The oscillator is always between
            ```-tmo_length``` and ```tmo_length```. Default: ```False```
        exclusive (bool): Exclusive period over ```n``` bars, or inclusively
            over ```n-1``` bars. Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): DataFrame.fillna(value)

    Returns:
        (pd.DataFrame): 4 columns
    """
    tmo_length = v_pos_default(tmo_length, 14)
    calc_length = v_pos_default(calc_length, 5)
    smooth_length = v_pos_default(smooth_length, 3)
    minimum = max(tmo_length, calc_length, smooth_length)
    open_ = v_series(open_, minimum)
    close = v_series(close, minimum)
    if open_ is None or close is None:
        return None

    mamode = v_mamode(mamode, "ema")
    stage = sum_signed_rolling_deltas(
        open_, close, tmo_length, exclusive=v_bool(exclusive, True)
    )
    if stage is None or stage.isna().all():
        return None

    # Each average is taken of the one before it.
    stages = []
    for period in (calc_length, smooth_length, smooth_length):
        stage = ma(mamode, stage, length=period)
        if stage is None or stage.isna().all():
            return None
        stages.append(stage)
    main, smooth = stages[1:]

    if v_bool(momentum, False):
        main_change = main.diff(tmo_length)
        smooth_change = smooth.diff(tmo_length)
    else:
        main_change = zeros(close.size)
        smooth_change = zeros(close.size)

    suffix = f"_{tmo_length}_{calc_length}_{smooth_length}"
    columns = {
        f"TMO{suffix}": main,
        f"TMOs{suffix}": smooth,
        f"TMOM{suffix}": main_change,
        f"TMOMs{suffix}": smooth_change,
    }
    return finish(
        columns, f"TMO{suffix}", "momentum", close.index, v_offset(offset),
        kwargs
    )
