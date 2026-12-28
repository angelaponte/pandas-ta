# -*- coding: utf-8 -*-
import numpy as np
from pandas import DataFrame, Series

from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.ma import ma
from pandas_ta.utils import (
    v_bool,
    v_mamode,
    v_offset,
    v_pos_default,
    v_scalar,
    v_series,
)
from pandas_ta.utils._result import finish
from pandas_ta.volatility import bbands, kc

from .mom import mom


def _state_column(state, known, asint):
    """The booleans in the requested dtype, missing where not known."""
    if known.all():
        return state.astype("int64") if asint else state
    column = state.astype("float64" if asint else object)
    column[~known] = np.nan
    return column


def _slope_columns(z):
    """The values of z, separated by their direction and their sign."""
    before = z.shift(1)
    up, down = z > before, z < before
    above, below = z > 0, z < 0
    conditions = {
        "SQZPRO_INC": up & (above | below),
        "SQZPRO_DEC": down & (above | below),
        "SQZPRO_PINC": up & above,
        "SQZPRO_PDEC": down & above,
        "SQZPRO_NDEC": down & below,
        "SQZPRO_NINC": up & below,
    }
    return {name: z.where(shown) for name, shown in conditions.items()}


def squeeze_pro(
    high: Series,
    low: Series,
    close: Series,
    bb_length: Int = None,
    bb_std: IntFloat = None,
    kc_length: Int = None,
    kc_scalar_narrow: IntFloat = None,
    kc_scalar_normal: IntFloat = None,
    kc_scalar_wide: IntFloat = None,
    mom_length: Int = None,
    mom_smooth: Int = None,
    use_tr: bool = None,
    mamode: str = None,
    prenan: bool = None,
    offset: Int = None,
    **kwargs: DictLike
) -> DataFrame:
    """Squeeze Pro

    This indicator, based on John Carter's "TTM Squeeze" indicator, attempts
    identify momentum using volatility with additional details.

    Sources:
        * John F. Carter, "Mastering the Trade", chapter 11
        * [usethinkscript](https://usethinkscript.com/threads/john-carters-squeeze-pro-indicator-for-thinkorswim-free.4021/)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        bb_length (int): BB period. Default: ```20```
        bb_std (float): BB Std. Dev. Default: ```2.0```
        kc_length (int): KC period. Default: ```20```
        kc_scalar_normal (float): Keltner Channel scalar for normal channel.
            Default: ```1.5```
        kc_scalar_narrow (float): Narrow channel KC scalar. Default: ```1```
        kc_scalar_wide (float): Wide channel KC scalar. Default: ```2```
        mom_length (int): Momentum Period. Default: ```12```
        mom_smooth (int): Momentum Smoothing period. Default: ```6```
        use_tr (bool): Use True Range for Keltner Channels. Default: ```True```
        mamode (str): See ```help(ta.ma)```. Default: ```"sma"```
        prenan (bool): The states are missing while there are no bands.
            Otherwise all of them are ```0``` there. Default: ```False```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        tr (bool): Alias of ```use_tr```. Overrides it when both are set.
        asint (bool): Returns as ```Int```. Default: ```True```
        detailed (value): Extra detailed. Default: ```False```
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 6 columns (_default_) or 12 columns if ```detailed=True```

    Warning:
        May be deprecated in the future and combined with ```squeeze```.
    """
    bb_length = v_pos_default(bb_length, 20)
    kc_length = v_pos_default(kc_length, 20)
    mom_length = v_pos_default(mom_length, 12)
    mom_smooth = v_pos_default(mom_smooth, 6)
    minimum = max(bb_length, kc_length, mom_length, mom_smooth) + 1
    high = v_series(high, minimum)
    low = v_series(low, minimum)
    close = v_series(close, minimum)
    if high is None or low is None or close is None:
        return None

    narrow = v_scalar(kc_scalar_narrow, 1)
    normal = v_scalar(kc_scalar_normal, 1.5)
    wide = v_scalar(kc_scalar_wide, 2)
    if not narrow < normal < wide:
        return None

    bb_std = v_pos_default(bb_std, 2.0)
    true_range = bool(kwargs.get("tr", v_bool(use_tr, True)))
    mamode = v_mamode(mamode, "sma")
    prenan = v_bool(prenan, False)
    offset = v_offset(offset)
    asint = kwargs.get("asint", True)

    momentum = mom(close, length=mom_length)
    if momentum is not None:
        momentum = ma(mamode, momentum, length=mom_smooth)
    bands = bbands(
        close, length=bb_length, lower_std=bb_std, upper_std=bb_std,
        mamode=mamode
    )
    if momentum is None or bands is None:
        return None
    bb_low, bb_high = (bands.iloc[:, i].to_numpy() for i in (0, 2))

    states = {}
    widths = {"WIDE": wide, "NORMAL": normal, "NARROW": narrow}
    for label, scalar in widths.items():
        channel = kc(
            high, low, close, length=kc_length, multiplier=scalar,
            mamode=mamode, tr=true_range
        )
        if channel is None:
            return None
        kc_low, kc_high = (channel.iloc[:, i].to_numpy() for i in (0, 2))
        inside = (bb_low > kc_low) & (bb_high < kc_high)
        states[f"SQZPRO_ON_{label}"] = inside
        if label == "WIDE":
            outside = (bb_low < kc_low) & (bb_high > kc_high)
            # Without both of the bands, the state is not known
            known = ~np.isnan(bb_low + bb_high + kc_low + kc_high)
            neither = known & ~(inside | outside)
    states["SQZPRO_OFF"] = outside
    states["SQZPRO_NO"] = neither

    source = "" if true_range else "hlr"
    name = (
        f"SQZPRO{source}_{bb_length}_{bb_std}_{kc_length}"
        f"_{wide}_{normal}_{narrow}"
    )
    shown = known if prenan else np.ones(known.size, dtype=bool)
    data = {name: momentum}
    for column, state in states.items():
        data[column] = _state_column(state, shown, asint)
    result = finish(data, name, "momentum", close.index, offset, kwargs)

    if kwargs.get("detailed", False):
        # The momentum is already shifted here, so no second offset
        details = finish(
            _slope_columns(result[name]), name, "momentum", close.index, 0,
            kwargs
        )
        for column in details.columns:
            result[column] = details[column]

    return result
