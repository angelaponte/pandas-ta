# -*- coding: utf-8 -*-
from numpy import maximum, minimum
from pandas import DataFrame, DatetimeIndex, Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import (
    v_bool,
    v_lowerbound,
    v_offset,
    v_pos_default,
    v_series,
    v_str
)

METHODS = ["camarilla", "classic", "fibonacci", "woodie"]
TIMEFRAMES = {"intraday": "D", "daily": None, "weekly": "W", "monthly": "M"}
# How many support and resistance levels are returned
LEVELS = {"basic": 0, "standard": 2, "extended": 4, "all": 4}



def _previous_bar(ohlc: DataFrame, freq: str) -> DataFrame:
    """Each row has the _ohlc_ of the last complete period before it"""
    if freq is None:
        return ohlc.shift(1)

    index = ohlc.index
    if index.tz is not None:
        index = index.tz_localize(None)
    period = index.to_period(freq)
    previous = ohlc.groupby(period).agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}
    ).shift(1).reindex(period)
    return previous.set_axis(ohlc.index, axis=0)


def _supports_resistances(method, pivot, high, low, close):
    """Distances are added to a base for a resistance and subtracted from a
    base for a support"""
    hl_range = high - low
    if method == "camarilla":
        distances = [1.1 / k * hl_range for k in (12, 6, 4, 2)]
        return [close - x for x in distances], [close + x for x in distances]

    if method == "fibonacci":
        distances = [k * hl_range for k in (0.382, 0.618, 1.0)]
        return [pivot - x for x in distances], [pivot + x for x in distances]

    supports = [2 * pivot - high, pivot - hl_range]
    resistances = [2 * pivot - low, pivot + hl_range]
    if method == "classic":
        supports += [low - k * (high - pivot) for k in (2, 3)]
        resistances += [high + k * (pivot - low) for k in (2, 3)]
    return supports, resistances


def cpr(
    open_: Series, high: Series, low: Series, close: Series,
    method: str = None, timeframe: str = None, levels: str = None,
    width_analysis: bool = None, price_position: bool = None,
    virgin_cpr: bool = None, width_narrow: IntFloat = None,
    width_wide: IntFloat = None, virgin_lookforward: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Central Pivot Range

    The pivot of the previous bar, or of the previous day, week or month, with
    the range around it. A narrow range often comes before a trend and a wide
    range before a sideways market.

    The width is negative if the top line is below the bottom line. This only
    depends on the previous bar, and the range is what is between both lines.

    Sources:
        * [pandas-ta-classic](https://github.com/xgboosted/pandas-ta-classic)

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        method (str): One of: ```"camarilla"```, ```"classic"```,
            ```"fibonacci"``` or ```"woodie"```. Default: ```"classic"```
        timeframe (str): Which bar to use: ```"daily"``` is the previous row
            and ```"intraday"```, ```"weekly"``` and ```"monthly"``` are the
            previous day, week and month. Default: ```"daily"```
        levels (str): ```"basic"``` has no supports and resistances,
            ```"standard"``` has 2 of each and ```"extended"``` or
            ```"all"``` up to 4 of each. Default: ```"standard"```
        width_analysis (bool): Include the width, the width as a percentage of
            the pivot and it's class: ```-1``` narrow, ```0``` medium and
            ```1``` wide. Default: ```True```
        price_position (bool): Include where ```close``` is: ```1``` above,
            ```0``` inside and ```-1``` below the range. Default: ```True```
        virgin_cpr (bool): Include whether the next bars do not touch the
            range. Default: ```False```
        width_narrow (float): Largest percentage of a narrow range.
            Default: ```0.5```
        width_wide (float): Smallest percentage of a wide range.
            Default: ```1.5```
        virgin_lookforward (int): Number of next bars. Default: ```5```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 11 columns, or more or less with other arguments

    Warning: Look Ahead
        ```virgin_cpr``` uses future bars. Do not use it in a backtest.
    """
    # Validate
    open_ = v_series(open_, 2)
    high = v_series(high, 2)
    low = v_series(low, 2)
    close = v_series(close, 2)

    if open_ is None or high is None or low is None or close is None:
        return

    method = v_str(method, "classic").lower()
    if method not in METHODS:
        method = "classic"
    timeframe = v_str(timeframe, "daily").lower()
    if timeframe not in TIMEFRAMES:
        timeframe = "daily"
    levels = v_str(levels, "standard").lower()
    if levels not in LEVELS:
        levels = "standard"
    width_analysis = v_bool(width_analysis, True)
    price_position = v_bool(price_position, True)
    virgin_cpr = v_bool(virgin_cpr, False)
    width_narrow = v_lowerbound(width_narrow, 0, 0.5, strict=False)
    width_wide = v_lowerbound(width_wide, 0, 1.5, strict=False)
    virgin_lookforward = v_pos_default(virgin_lookforward, 5)
    offset = v_offset(offset)

    freq = TIMEFRAMES[timeframe]
    if freq is not None and not isinstance(close.index, DatetimeIndex):
        print(
            f"[X] cpr requires a DatetimeIndex for timeframe='{timeframe}', "
            "or \"timestamps\" with Polars."
        )
        return

    # Calculate
    previous = _previous_bar(DataFrame(
        {"open": open_, "high": high, "low": low, "close": close}
    ), freq)
    high_, low_, close_ = previous.high, previous.low, previous.close

    if method == "woodie":
        pivot = 0.25 * (high_ + low_ + 2 * close_)
    else:
        pivot = (high_ + low_ + close_) / 3
    bottom = 0.5 * (high_ + low_)
    top = 2 * pivot - bottom
    data = {"CPR_TC": top, "CPR_PIVOT": pivot, "CPR_BC": bottom}
    # After a close in the lower half of the bar, "top" is below "bottom"
    upper, lower = maximum(top, bottom), minimum(top, bottom)

    supports, resistances = _supports_resistances(
        method, pivot, high_, low_, close_
    )
    n = LEVELS[levels]
    data |= {f"CPR_R{i}": x for i, x in enumerate(resistances[:n], 1)}
    data |= {f"CPR_S{i}": x for i, x in enumerate(supports[:n], 1)}

    if width_analysis:
        width = top - bottom
        percent = 100 * width / pivot.where(pivot != 0)
        size = (percent.abs() > width_wide).astype(float) \
            - (percent.abs() < width_narrow).astype(float)
        data["CPR_WIDTH"] = width
        data["CPR_WIDTH_PCT"] = percent
        data["CPR_WIDTH_CLASS"] = size.where(percent.notna())

    if price_position:
        position = (close > upper).astype(float) \
            - (close < lower).astype(float)
        data["CPR_POSITION"] = position.where(close.notna() & top.notna())

    if virgin_cpr:
        touched = Series(False, index=close.index)
        for i in range(1, virgin_lookforward + 1):
            touched |= (high.shift(-i) >= lower) & (low.shift(-i) <= upper)
        virgin = top.notna() & ~touched
        # The last bars do not have enough next bars
        virgin.iloc[-virgin_lookforward:] = False
        data["CPR_VIRGIN"] = virgin.astype(int)

    df = DataFrame(data, index=close.index)

    # Offset
    if offset != 0:
        df = df.shift(offset)

    # Fill
    if "fillna" in kwargs:
        df.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    df.name = "CPR"
    df.category = "trend"

    return df
