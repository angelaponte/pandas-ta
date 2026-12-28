# -*- coding: utf-8 -*-
import numpy as np
from pandas import DataFrame, Series

from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.overlap import ema, linreg, sma
from pandas_ta.utils import (
    v_bool,
    v_mamode,
    v_offset,
    v_pos_default,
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
        "SQZ_INC": up & (above | below),
        "SQZ_DEC": down & (above | below),
        "SQZ_PINC": up & above,
        "SQZ_PDEC": down & above,
        "SQZ_NDEC": down & below,
        "SQZ_NINC": up & below,
    }
    return {name: z.where(shown) for name, shown in conditions.items()}


def squeeze(
    high: Series,
    low: Series,
    close: Series,
    bb_length: Int = None,
    bb_std: IntFloat = None,
    kc_length: Int = None,
    kc_scalar: IntFloat = None,
    mom_length: Int = None,
    mom_smooth: Int = None,
    use_tr: bool = None,
    mamode: str = None,
    prenan: bool = None,
    offset: Int = None,
    **kwargs: DictLike
) -> DataFrame:
    """Squeeze

    This indicator, based on John Carter's "TTM Squeeze" indicator, attempts
    identify momentum using volatility.

    Sources:
        * John F. Carter, "Mastering the Trade", chapter 11
        * [thinkorswim](https://tlc.thinkorswim.com/center/reference/Tech-Indicators/studies-library/T-U/TTM-Squeeze)
        * [tradestation](https://tradestation.tradingappstore.com/products/TTMSqueeze)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        bb_length (int): BB period. Default: ```20```
        bb_std (float): BB Std. Dev. Default: ```2.0```
        kc_length (int): KC period. Default: ```20```
        kc_scalar (float): KC scalar. Default: ```1.5```
        mom_length (int): Momentum Period. Default: ```12```
        mom_smooth (int): Momentum Smoothing period. Default: ```6```
        use_tr (bool): Use True Range for Keltner Channels. Default: ```True```
        mamode (str): One of: "ema" or "sma". Default: ```"sma"```
        prenan (bool): The states are missing while there are no bands.
            Otherwise all of them are ```0``` there. Default: ```False```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        tr (bool): Alias of ```use_tr```. Overrides it when both are set.
        asint (bool): Returns as ```Int```. Default: ```True```
        lazybear (value): The momentum is a linear regression of the close
            minus the average of its range and its moving average, as in
            the TradingView script of LazyBear. Default: ```False```
        detailed (value): Extra detailed. Default: ```False```
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame):
            * Default: 4 columns
            * Detailed: 10 columns

    Note: Volatility
        * Increasing: ```kc``` and ```bbands``` difference increases
        * Decreasing: ```kc``` and ```bbands```  difference decreases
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

    bb_std = v_pos_default(bb_std, 2.0)
    kc_scalar = v_pos_default(kc_scalar, 1.5)
    true_range = bool(kwargs.get("tr", v_bool(use_tr, True)))
    mamode = v_mamode(mamode, "sma")
    prenan = v_bool(prenan, False)
    offset = v_offset(offset)
    asint = kwargs.get("asint", True)
    lazybear = kwargs.get("lazybear", False)

    bands = bbands(
        close, length=bb_length, lower_std=bb_std, upper_std=bb_std,
        mamode=mamode
    )
    channel = kc(
        high, low, close, length=kc_length, multiplier=kc_scalar,
        mamode=mamode, tr=true_range
    )
    if bands is None or channel is None:
        return None

    if lazybear:
        top = high.rolling(kc_length).max().to_numpy()
        bottom = low.rolling(kc_length).min().to_numpy()
        basis = channel.iloc[:, 1].to_numpy()
        fair = 0.5 * (0.5 * (top + bottom) + basis)
        momentum = linreg(close - fair, length=kc_length)
    else:
        momentum = mom(close, length=mom_length)
        if momentum is not None:
            average = ema if mamode.lower() == "ema" else sma
            momentum = average(momentum, length=mom_smooth)
    if momentum is None:
        return None

    bb_low, bb_high = (bands.iloc[:, i].to_numpy() for i in (0, 2))
    kc_low, kc_high = (channel.iloc[:, i].to_numpy() for i in (0, 2))
    inside = (bb_low > kc_low) & (bb_high < kc_high)
    outside = (bb_low < kc_low) & (bb_high > kc_high)
    # Without both of the bands, the state is not known
    known = ~np.isnan(bb_low + bb_high + kc_low + kc_high)

    source = "" if true_range else "hlr"
    variant = "_LB" if lazybear else ""
    name = (
        f"SQZ{source}_{bb_length}_{bb_std}_{kc_length}_{kc_scalar}{variant}"
    )
    shown = known if prenan else np.ones(known.size, dtype=bool)
    data = {
        name: momentum,
        "SQZ_ON": _state_column(inside, shown, asint),
        "SQZ_OFF": _state_column(outside, shown, asint),
        "SQZ_NO": _state_column(known & ~(inside | outside), shown, asint),
    }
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
