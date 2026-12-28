# -*- coding: utf-8 -*-
# Adapted from Wickra (MIT License), rewritten in Python with changes. See
# THIRD_PARTY_LICENSES.
"""Sessions and seasons from the R community. They need a DatetimeIndex"""
from numba import njit
from numpy import (
    append,
    array,
    cumsum,
    full,
    inf,
    int64,
    isnan,
    nan,
    sqrt,
    zeros
)
from pandas import DataFrame, DatetimeIndex, Series
from pandas_ta._typing import Array, DictLike, Int, Tuple
from pandas_ta.utils import v_anchor, v_choice, v_datetime_ordered, v_pos_default
from pandas_ta.utils._arrays import divide, groups, shift, sma, v_arrays
from pandas_ta.utils._result import finish

__all__ = [
    "opening_range",
    "overnight",
    "seasonal",
    "seasonal_volume",
    "session_adr",
    "session_hl",
    "session_range",
    "turn_of_month",
]


def session_adr(
    high: Series, low: Series, length: Int = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Average Daily Range

    The average difference between the highest and the lowest price of the last
    days, for bars of any size. The current day is not complete, so it is not
    included.

    Sources:
        * [Investopedia](https://www.investopedia.com/terms/a/average-daily-trading-range.asp)

    See Also:
        ```adr``` for the average range of the bars

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        length (int): Number of days. Default: ```14```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 14)
    data = v_arrays(length, high, low)
    if data is None:
        return

    # Calculate
    h, l = data
    if not v_datetime_ordered(high):
        return
    days = _days(high.index)
    daily = Series(h).groupby(days).max() - Series(l).groupby(days).min()
    result = shift(sma(daily.to_numpy(), length))[days]

    # Offset, Fill, Name and Category
    return finish(result, f"SADR_{length}", "session", high.index, offset, kwargs)


def _days(index: DatetimeIndex) -> Array:
    """The number of the day of each bar: 0 for the first one"""
    days = groups(index, "D")
    return append(0, cumsum(days[1:] != days[:-1]))


def opening_range(
    high: Series, low: Series, close: Series, length: Int = None,
    anchor: str = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Opening Range

    The highest and lowest price of the first bars of each session, for
    breakouts. With one hour it is also known as Initial Balance.

    Sources:
        * Toby Crabel, "Day Trading with Short Term Price Patterns and
          Opening Range Breakout", 1990

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): Number of bars. The default is half an hour for bars of 5
            minutes. Default: ```6```
        anchor (str): Length of a session, like ```"D"``` or ```"W"```.
            Default: ```"D"```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns: Low, high, and the distance of the close
            from their middle. They change until the opening range is complete
    """
    # Validate
    length = v_pos_default(length, 6)
    anchor = v_anchor(anchor, "D")
    data = v_arrays(length, high, low, close)
    if data is None:
        return

    # Calculate
    h, l, c = data
    if not v_datetime_ordered(close):
        return
    low, high_ = nb_opening_range(groups(close.index, anchor), h, l, length)
    _props = f"_{length}_{anchor}"

    # Offset, Fill, Name and Category
    data = {
        f"ORl{_props}": low,
        f"ORh{_props}": high_,
        f"ORd{_props}": c - (low + high_) / 2
    }
    return finish(data, f"OR{_props}", "session", high.index, offset, kwargs)


@njit(cache=True)
def nb_opening_range(group, high, low, n):
    m = high.size
    lows, highs = full(m, nan), full(m, nan)
    bars, lowest, highest = 0, inf, -inf
    for i in range(m):
        if i > 0 and group[i] != group[i - 1]:
            bars, lowest, highest = 0, inf, -inf
        if isnan(high[i]) or isnan(low[i]):
            continue
        if bars < n:
            bars += 1
            lowest, highest = min(lowest, low[i]), max(highest, high[i])
        lows[i], highs[i] = lowest, highest
    return lows, highs


def overnight(
    open_: Series, close: Series, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Overnight and Intraday Return

    The return from the last close of the previous day to the first open of the
    day, or gap, and the one from this open to the current close.

    Sources:
        * Michael J. Cooper, Michael T. Cliff, Huseyin Gulen, "Return
          Differences between Trading and Non-Trading Hours: Like Night and
          Day", 2008

    Parameters:
        open_ (pd.Series): ```open``` Series
        close (pd.Series): ```close``` Series
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: 0.01 means 1%
    """
    # Validate
    data = v_arrays(1, open_, close)
    if data is None:
        return

    # Calculate
    o, c = data
    if not v_datetime_ordered(close):
        return
    first, last = nb_overnight(_days(close.index), o, c)

    # Offset, Fill, Name and Category
    data = {
        "GAPR": divide(first, last) - 1,
        "DAYR": divide(c, first) - 1
    }
    return finish(data, "OVERNIGHT", "session", open_.index, offset, kwargs)


@njit(cache=True)
def nb_overnight(days, open_, close):
    """First open of the day, and last close of the day before"""
    m = close.size
    firsts, lasts = full(m, nan), full(m, nan)
    first, last, previous = nan, nan, nan
    for i in range(m):
        if i > 0 and days[i] != days[i - 1]:
            first, previous = nan, last
        if isnan(open_[i]) or isnan(close[i]):
            continue
        if isnan(first):
            first = open_[i]
        firsts[i], lasts[i], last = first, previous, close[i]
    return firsts, lasts


def seasonal(
    close: Series, season: str = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Seasonal Returns

    The average and the standard deviation of all returns until now with the
    same hour, weekday, day of the month or month, and how unusual the return
    is compared with the previous ones.

    Sources:
        * Kenneth R. French, "Stock Returns and the Weekend Effect", 1980

    Parameters:
        close (pd.Series): ```close``` Series
        season (str): ```"time"``` for the time of the day, ```"hour"```,
            ```"weekday"```, ```"day"``` or ```"month"```. Default:
            ```"hour"```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns: Average, standard deviation, and Z-Score. It
            uses the time zone of the index

    Note:
        The averages only include the bars until each bar, so the first
        ones of a DataFrame are less reliable.
    """
    # Validate
    season = v_choice(season, "hour", SEASONS)
    data = v_arrays(1, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    if not v_datetime_ordered(close):
        return
    values, size = _season(close.index, season)
    average, spread, zscore = nb_seasonal(values, size, nb_returns(c))

    # Offset, Fill, Name and Category
    data = {
        f"SEAS_{season}": average,
        f"SEASs_{season}": spread,
        f"SEASz_{season}": zscore
    }
    return finish(data, f"SEAS_{season}", "session", close.index, offset, kwargs)


SEASONS = ("time", "hour", "weekday", "day", "month")


def _season(index: DatetimeIndex, season: str) -> Tuple[Array, Int]:
    """The season of each bar, and a number that is larger than all"""
    if season == "time":
        values = index.hour * 60 + index.minute
    elif season == "weekday":
        values = index.day_of_week
    elif season in ("day", "month"):
        values = getattr(index, season)
    else:
        values = index.hour
    return array(values, dtype=int64), 24 * 60


@njit(cache=True)
def nb_returns(close):
    """Change from the last price that is not missing"""
    result = full(close.size, nan)
    last = nan
    for i in range(close.size):
        if not isnan(close[i]):
            if last != 0:
                result[i] = close[i] / last - 1
            last = close[i]
    return result


@njit(cache=True)
def nb_seasonal(season, size, x):
    m = x.size
    average, spread, zscore = full(m, nan), full(m, nan), full(m, nan)
    count, mean, squares = zeros(size), zeros(size), zeros(size)
    for i in range(m):
        k = season[i]
        if isnan(x[i]):
            continue
        d = x[i] - mean[k]
        if count[k] > 1:
            before = sqrt(squares[k] / (count[k] - 1))
            zscore[i] = d / before if before > 0 else 0.0
        count[k] += 1
        mean[k] += d / count[k]
        squares[k] += d * (x[i] - mean[k])
        average[i] = mean[k]
        if count[k] > 1:
            spread[i] = sqrt(squares[k] / (count[k] - 1))
    return average, spread, zscore


def seasonal_volume(
    volume: Series, season: str = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Seasonal Volume

    The average volume of all bars until now with the same hour, weekday, day
    of the month or month, and the volume divided by the average of the
    previous ones. So a busy open is not taken for an unusual volume.

    See Also:
        ```rvol```

    Parameters:
        volume (pd.Series): ```volume``` Series
        season (str): ```"time"``` for the time of the day, ```"hour"```,
            ```"weekday"```, ```"day"``` or ```"month"```. Default:
            ```"hour"```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: Average, and relative volume. It uses the
            time zone of the index
    """
    # Validate
    season = v_choice(season, "hour", SEASONS)
    data = v_arrays(1, volume)
    if data is None:
        return

    # Calculate
    v = data[0]
    if not v_datetime_ordered(volume):
        return
    values, size = _season(volume.index, season)
    average, relative = nb_seasonal_volume(values, size, v)

    # Offset, Fill, Name and Category
    data = {
        f"SEASV_{season}": average,
        f"SEASVr_{season}": relative
    }
    return finish(data, f"SEASV_{season}", "session", volume.index, offset, kwargs)


@njit(cache=True)
def nb_seasonal_volume(season, size, x):
    average, relative = full(x.size, nan), full(x.size, nan)
    count, total = zeros(size), zeros(size)
    for i in range(x.size):
        k = season[i]
        if isnan(x[i]):
            continue
        if total[k] > 0:
            relative[i] = x[i] / (total[k] / count[k])
        count[k] += 1
        total[k] += x[i]
        average[i] = total[k] / count[k]
    return average, relative


def session_hl(
    high: Series, low: Series, anchor: str = None, offset: Int = None,
    **kwargs: DictLike
) -> DataFrame:
    """Session High and Low

    The highest and the lowest price since the start of the session.

    See Also:
        ```vwap``` with the same ```anchor```

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        anchor (str): Length of a session, like ```"D"``` or ```"W"```.
            Default: ```"D"```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: Low and high
    """
    # Validate
    anchor = v_anchor(anchor, "D")
    data = v_arrays(1, high, low)
    if data is None:
        return

    # Calculate
    h, l = data
    if not v_datetime_ordered(high):
        return
    group = groups(high.index, anchor)
    low_, high_ = nb_opening_range(group, h, l, h.size)

    # Offset, Fill, Name and Category
    data = {
        f"SESSl_{anchor}": low_,
        f"SESSh_{anchor}": high_
    }
    return finish(data, f"SESS_{anchor}", "session", high.index, offset, kwargs)


def session_range(
    high: Series, low: Series, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Session Ranges

    The difference between the highest and the lowest price of the day in the
    hours 0 to 8, 8 to 16 and 16 to 24. In UTC, these are about the sessions of
    Asia, Europe and America.

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns: One for each session, that are empty until
            it starts. It uses the time zone of the index
    """
    # Validate
    data = v_arrays(1, high, low)
    if data is None:
        return

    # Calculate
    h, l = data
    if not v_datetime_ordered(high):
        return
    sessions = array(high.index.hour // 8, dtype=int64)
    asia, europe, america = nb_session_range(_days(high.index), sessions, h, l)

    # Offset, Fill, Name and Category
    data = {
        "SRANGE_ASIA": asia,
        "SRANGE_EU": europe,
        "SRANGE_US": america
    }
    return finish(data, "SRANGE", "session", high.index, offset, kwargs)


@njit(cache=True)
def nb_session_range(days, sessions, high, low):
    result = full((3, high.size), nan)
    lowest, highest = full(3, inf), full(3, -inf)
    for i in range(high.size):
        if i > 0 and days[i] != days[i - 1]:
            lowest[:], highest[:] = inf, -inf
        if isnan(high[i]) or isnan(low[i]):
            continue
        k = sessions[i]
        lowest[k] = min(lowest[k], low[i])
        highest[k] = max(highest[k], high[i])
        for k in range(3):
            if highest[k] >= lowest[k]:
                result[k, i] = highest[k] - lowest[k]
    return result


def turn_of_month(
    close: Series, first: Int = None, last: Int = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Turn of the Month

    The average return of all days until now that are among the first or the
    last ones of a month, when prices have often risen. The current day is not
    included.

    Sources:
        * Josef Lakonishok and Seymour Smidt, "Are Seasonal Anomalies Real?
          A Ninety-Year Perspective", 1988

    Parameters:
        close (pd.Series): ```close``` Series
        first (int): Number of calendar days at the start of the month.
            Default: ```3```
        last (int): Number of calendar days at its end. Default: ```3```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. 0.01 means 1%
    """
    # Validate
    first = v_pos_default(first, 3)
    last = v_pos_default(last, 3)
    data = v_arrays(1, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    if not v_datetime_ordered(close):
        return
    index, days = close.index, _days(close.index)
    left = array(index.days_in_month - index.day)
    turn = (array(index.day) <= first) | (left < last)
    result = nb_turn_of_month(days, turn, c)

    # Offset, Fill, Name and Category
    return finish(
        result, f"TOM_{first}_{last}", "session", close.index, offset, kwargs
    )


@njit(cache=True)
def nb_turn_of_month(days, turn, close):
    result = full(close.size, nan)
    count, total, last, before = 0, 0.0, nan, nan
    for i in range(close.size):
        if i > 0 and days[i] != days[i - 1]:
            if turn[i - 1] and before != 0 and not isnan(last / before):
                count, total = count + 1, total + last / before - 1
            before = last
        if isnan(close[i]):
            continue
        last = close[i]
        if count > 0:
            result[i] = total / count
    return result
