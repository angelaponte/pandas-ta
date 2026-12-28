# -*- coding: utf-8 -*-
from numpy import nan, where, zeros_like
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import (
    nb_nonzero_range,
    v_anchor,
    v_choice,
    v_datetime_ordered,
    v_offset,
    v_series
)
from pandas_ta.utils._arrays import groups

METHODS = (
    "traditional", "fibonacci", "woodie", "classic", "demark", "camarilla"
)



def pivot_camarilla(high, low, close):
    tp = (high + low + close) / 3
    hl_range = nb_nonzero_range(high, low)

    s1 = close - 11 / 120 * hl_range
    s2 = close - 11 / 60 * hl_range
    s3 = close - 0.275 * hl_range
    s4 = close - 0.55 * hl_range

    r1 = close + 11 / 120 * hl_range
    r2 = close + 11 / 60 * hl_range
    r3 = close + 0.275 * hl_range
    r4 = close + 0.55 * hl_range

    return tp, s1, s2, s3, s4, r1, r2, r3, r4


def pivot_classic(high, low, close):
    tp = (high + low + close) / 3
    hl_range = nb_nonzero_range(high, low)

    s1 = 2 * tp - high
    s2 = tp - hl_range
    s3 = tp - 2 * hl_range
    s4 = tp - 3 * hl_range

    r1 = 2 * tp - low
    r2 = tp + hl_range
    r3 = tp + 2 * hl_range
    r4 = tp + 3 * hl_range

    return tp, s1, s2, s3, s4, r1, r2, r3, r4


def pivot_demark(open_, high, low, close):
    # Each period has it's own condition
    tp = where(
        close == open_, 0.25 * (high + low + 2 * close),
        where(
            close > open_,
            0.25 * (2 * high + low + close), 0.25 * (high + 2 * low + close)
        )
    )

    s1 = 2 * tp - high
    r1 = 2 * tp - low

    return tp, s1, r1


def pivot_fibonacci(high, low, close):
    tp = (high + low + close) / 3
    hl_range = nb_nonzero_range(high, low)

    s1 = tp - 0.382 * hl_range
    s2 = tp - 0.618 * hl_range
    s3 = tp - hl_range

    r1 = tp + 0.382 * hl_range
    r2 = tp + 0.618 * hl_range
    r3 = tp + hl_range

    return tp, s1, s2, s3, r1, r2, r3


def pivot_traditional(high, low, close):
    tp = (high + low + close) / 3
    hl_range = nb_nonzero_range(high, low)

    s1 = 2 * tp - high
    s2 = tp - hl_range
    s3 = 2 * tp - (2 * high - low)
    s4 = 3 * tp - (3 * high - low)

    r1 = 2 * tp - low
    r2 = tp +  hl_range
    r3 = 2 * tp + (high - 2 * low)
    r4 = 3 * tp + (high - 3 * low)

    return tp, s1, s2, s3, s4, r1, r2, r3, r4


def pivot_woodie(open_, high, low):
    tp = (2 * open_ + high + low) / 4
    hl_range = nb_nonzero_range(high, low)

    s1 = 2 * tp - high
    s2 = tp - hl_range
    s3 = low - 2 * (high - tp)
    s4 = s3 - hl_range

    r1 = 2 * tp - low
    r2 = tp + hl_range
    r3 = high + 2 * (tp - low)
    r4 = r3 + hl_range

    return tp, s1, s2, s3, s4, r1, r2, r3, r4


def pivots(
    open_: Series, high: Series,
    low: Series, close: Series,
    method: str = None, anchor: str = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Pivot Points

    Pivot Points attempt to identify support and resistance levels.
    There are many different methods of calculating Pivot Points. The most
    common (and default) method is: Traditional. Other methods include:
    Camarilla, Classic, Demark, Fibonacci, and Woodie.

    Sources:
        * [sierrachart](https://www.sierrachart.com/index.php?page=doc/PivotPoints.html)

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        method (str): One of: ```"traditional"```, ```"fibonacci"```,
            ```"woodie"```, ```"classic"```, ```"demark"``` or
            ```"camarilla"```. Default: ```"traditional"```
        anchor (str): The period of the levels, like ```"D"```, ```"W"``` or
            ```"4H"```. Default: ```"D"```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3, 7 or 9 columns

    Note:
        [Pandas Offset Aliases](https://pandas.pydata.org/pandas-docs/stable/user_guide/timeseries.html#timeseries-offset-aliases)
    """
    # Validate
    open_ = v_series(open_)
    high = v_series(high)
    low = v_series(low)
    close = v_series(close)

    if open_ is None or high is None or low is None or close is None:
        return None

    method = v_choice(method, "traditional", METHODS)
    anchor = v_anchor(anchor, "D")
    offset = v_offset(offset)

    if close.index.size < 3:
        return  # Emergency Break

    if not v_datetime_ordered(close):
        print("[!] Pivots requires an ordered DatetimeIndex, or \"timestamps\" with Polars.")
        return

    dt_index = close.index
    periods = groups(dt_index, anchor)

    # The ohlc of each anchor period
    df = DataFrame(
        data={"open": open_, "high": high, "low": low, "close": close}
    ).set_axis(periods).groupby(level=0).agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}
    ).dropna()

    if df.empty:
        return

    np_open = df.open.to_numpy()
    # Woodie uses the open of the period that the pivots are for
    np_open_next = df.open.shift(-1).to_numpy()
    np_high = df.high.to_numpy()
    np_low = df.low.to_numpy()
    np_close = df.close.to_numpy()

    # Create nan arrays for "demark" and "fibonacci" pivots
    _nan_array = zeros_like(np_close)
    _nan_array[:] = nan
    tp = s1 = s2 = s3 = s4 = r1 = r2 = r3 = r4 = _nan_array

    # Calculate
    if method == "camarilla":
        tp, s1, s2, s3, s4, r1, r2, r3, r4 = \
            pivot_camarilla(np_high, np_low, np_close)

    elif method == "classic":
        tp, s1, s2, s3, s4, r1, r2, r3, r4 = \
            pivot_classic(np_high, np_low, np_close)

    elif method == "demark":
        tp, s1, r1 = pivot_demark(np_open, np_high, np_low, np_close)

    elif method == "fibonacci":
        tp, s1, s2, s3, r1, r2, r3 = pivot_fibonacci(np_high, np_low, np_close)

    elif method == "woodie":
        tp, s1, s2, s3, s4, r1, r2, r3, r4 = \
            pivot_woodie(np_open_next, np_high, np_low)

    else: # Traditional
        tp, s1, s2, s3, s4, r1, r2, r3, r4 = \
            pivot_traditional(np_high, np_low, np_close)

    # Name and Category
    _props = f"PIVOTS_{method[:4].upper()}_{anchor}"
    df[f"{_props}_P"] = tp
    df[f"{_props}_S1"], df[f"{_props}_S2"] = s1, s2
    df[f"{_props}_S3"], df[f"{_props}_S4"] = s3, s4
    df[f"{_props}_R1"], df[f"{_props}_R2"] = r1, r2
    df[f"{_props}_R3"], df[f"{_props}_R4"] = r3, r4

    # Pivots are for the period that follows, i.e. the next bar's period
    df = df.shift(1).reindex(periods)
    df.index = dt_index

    df = df.iloc[:,4:]

    if method in ["demark", "fibonacci"]:
        unused = ["S4", "R4"]
        if method == "demark":
            unused += ["S2", "S3", "R2", "R3"]
        df = df.drop(columns=[f"{_props}_{x}" for x in unused])

    # Offset
    if offset != 0:
        df = df.shift(offset)

    # Fill
    if "fillna" in kwargs:
        df = df.fillna(kwargs["fillna"])

    df.name = _props
    df.category = "overlap"

    return df
