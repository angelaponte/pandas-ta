# -*- coding: utf-8 -*-
# Adapted from Wickra (MIT License), rewritten in Python with changes. See
# THIRD_PARTY_LICENSES.
"""Charts that have a new bar when something happens instead of regularly

Like those of ```renko```, the results have their own index: the bar on which
each of the new bars was complete. The last one is only included if it is.
"""
from numba import njit
from numpy import (
    append,
    abs as np_abs,
    array,
    copysign,
    empty,
    flatnonzero,
    floor,
    inf,
    isfinite,
    isnan,
    maximum,
    minimum,
    zeros
)
from pandas import DataFrame, Series
from pandas_ta._typing import Any, Array, DictLike, Int, IntFloat, List
from pandas_ta.utils import v_pos_default
from pandas_ta.utils._arrays import first_price, v_arrays
from pandas_ta.utils._memory import v_memory
from pandas_ta.utils._result import finish

__all__ = [
    "dollar_bars",
    "imbalance_bars",
    "kagi",
    "line_break_bars",
    "pnf",
    "range_bars",
    "run_bars",
    "tick_bars",
    "volume_bars",
]


def _prices(*series: Series) -> Any:
    """The values without the missing bars, and their index"""
    data = v_arrays(1, *series)
    if data is None:
        return None, None
    valid = ~isnan(sum(data))
    if not valid.any():
        return None, None
    return [x[valid] for x in data], series[0].index[valid]


def _join(data: List[Array], index: Any, last: Array, name: str) -> DataFrame:
    """Combines all bars until each of the ```last``` ones"""
    if last.size == 0:
        first = last
    else:
        first = append(0, last[:-1] + 1)
        data = [x[:last[-1] + 1] for x in data]
    names = ["open", "high", "low", "close", "volume"]
    how = [None, maximum, minimum, None, None]
    result = {}
    for i, x in enumerate(data):
        if i == 0:
            values = x[first]
        elif i == 3:
            values = x[last]
        elif last.size == 0:
            values = x[last]
        elif i == 4:
            total = append(0, x.cumsum())
            values = total[last + 1] - total[first]
        else:
            values = how[i].reduceat(x, first)
        result[names[i]] = values
    return finish(result, name, "candle", index[last])


@njit(cache=True)
def nb_ends_of_sum(x, size):
    """The bars where the sum since the last of them reaches the size"""
    ends = zeros(x.size)
    total = 0.0
    for i in range(x.size):
        total += x[i]
        if total >= size:
            ends[i], total = 1.0, 0.0
    return ends


def tick_bars(
    open_: Series, high: Series, low: Series, close: Series, volume: Series,
    length: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Tick Bars

    Combines the same number of trades, or of smaller bars, into each bar.

    Sources:
        * Marcos Lopez de Prado, "Advances in Financial Machine Learning", 2018

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        volume (pd.Series): ```volume``` Series
        length (int): Number of bars. Default: ```10```

    Returns:
        (pd.DataFrame): A row for each new bar, with the index of its last one,
            and 5 columns: open, high, low, close and volume
    """
    # Validate
    length = int(v_pos_default(length, 10))
    data, index = _prices(open_, high, low, close, volume)
    if data is None:
        return

    # Calculate
    last = flatnonzero((1 + array(range(data[0].size))) % length == 0)
    return _join(data, index, last, f"TICKBARS_{length}")


def volume_bars(
    open_: Series, high: Series, low: Series, close: Series, volume: Series,
    size: IntFloat = None, **kwargs: DictLike
) -> DataFrame:
    """Volume Bars

    Combines bars until they have a certain volume, so there are more of them
    if the market is active.

    Sources:
        * Marcos Lopez de Prado, "Advances in Financial Machine Learning", 2018

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        volume (pd.Series): ```volume``` Series
        size (float): Smallest volume of a bar. Default: the volume of the
            first 10 bars

    Returns:
        (pd.DataFrame): A row for each new bar, with the index of its last one,
            and 5 columns: open, high, low, close and volume
    """
    # Validate
    data, index = _prices(open_, high, low, close, volume)
    if data is None:
        return
    size = float(v_pos_default(size, data[4][:10].sum()))
    if not size > 0:
        return

    # Calculate
    last = flatnonzero(nb_ends_of_sum(data[4], size))
    return _join(data, index, last, f"VOLBARS_{size:g}")


def dollar_bars(
    open_: Series, high: Series, low: Series, close: Series, volume: Series,
    size: IntFloat = None, **kwargs: DictLike
) -> DataFrame:
    """Dollar Bars

    Combines bars until a certain value was traded: the sum of the closes
    multiplied by the volumes. Unlike ```volume_bars```, they do not become
    more frequent if the price of the asset falls.

    Sources:
        * Marcos Lopez de Prado, "Advances in Financial Machine Learning", 2018

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        volume (pd.Series): ```volume``` Series
        size (float): Smallest value of a bar. Default: the value of the first
            10 bars

    Returns:
        (pd.DataFrame): A row for each new bar, with the index of its last one,
            and 5 columns: open, high, low, close and volume
    """
    # Validate
    data, index = _prices(open_, high, low, close, volume)
    if data is None:
        return
    value = data[3] * data[4]
    size = float(v_pos_default(size, value[:10].sum()))
    if not size > 0:
        return

    # Calculate
    last = flatnonzero(nb_ends_of_sum(value, size))
    return _join(data, index, last, f"DOLLARBARS_{size:g}")


@njit(cache=True)
def nb_ends_of_imbalance(close, threshold):
    ends = zeros(close.size)
    total = side = 0.0
    for i in range(1, close.size):
        if close[i] != close[i - 1]:
            side = 1.0 if close[i] > close[i - 1] else -1.0
        total += side
        if abs(total) >= threshold:
            ends[i], total = total, 0.0
    return ends


def imbalance_bars(
    open_: Series, high: Series, low: Series, close: Series,
    length: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Imbalance Bars

    Combines bars until there are some more rising than falling ones, or the
    other way around. A bar without a change counts like the one before.

    Sources:
        * Marcos Lopez de Prado, "Advances in Financial Machine Learning", 2018

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): Difference between the numbers of both. Default: ```5```

    Returns:
        (pd.DataFrame): A row for each new bar, with the index of its last one,
            and 5 columns: open, high, low, close and direction, which is
            ```1``` or ```-1```
    """
    # Validate
    length = int(v_pos_default(length, 5))
    data, index = _prices(open_, high, low, close)
    if data is None:
        return

    # Calculate
    ends = nb_ends_of_imbalance(data[3], length)
    last = flatnonzero(ends)
    result = _join(data, index, last, f"IMBBARS_{length}")
    result["direction"] = (ends[last] > 0) * 2.0 - 1
    return result


@njit(cache=True)
def nb_ends_of_runs(close, n):
    ends = zeros(close.size)
    count, side = 0, 0.0
    for i in range(1, close.size):
        change = float((close[i] > close[i - 1]) - (close[i] < close[i - 1]))
        if change != 0 and change != side:
            count, side = 1, change
        elif side != 0:
            count += 1
        if count >= n:
            ends[i], count, side = side, 0, 0.0
    return ends


def run_bars(
    open_: Series, high: Series, low: Series, close: Series,
    length: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Run Bars

    Combines bars until the close has moved some times in a row in the same
    direction. A bar without a change continues the run.

    Sources:
        * Marcos Lopez de Prado, "Advances in Financial Machine Learning", 2018

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): Length of the runs. Default: ```3```

    Returns:
        (pd.DataFrame): A row for each new bar, with the index of its last one,
            and 5 columns: open, high, low, close and direction, which is
            ```1``` or ```-1```
    """
    # Validate
    length = int(v_pos_default(length, 3))
    data, index = _prices(open_, high, low, close)
    if data is None:
        return

    # Calculate
    ends = nb_ends_of_runs(data[3], length)
    last = flatnonzero(ends)
    result = _join(data, index, last, f"RUNBARS_{length}")
    result["direction"] = ends[last]
    return result


def _close(close: Series, size: IntFloat, part: IntFloat) -> Any:
    """The close, its index, and the size or a part of the first close"""
    data, index = _prices(close)
    if data is None:
        return None, None, None
    x = data[0]
    size = float(v_pos_default(size, part * abs(first_price(x))))
    if not 0 < size < inf or not isfinite(float(np_abs(x).max()) / size):
        return None, None, None  # There is no number of bars
    return x, index, size


def range_bars(
    close: Series, size: IntFloat = None, **kwargs: DictLike
) -> DataFrame:
    """Range Bars

    A new bar whenever the price has moved by a certain size. Unlike with
    ```renko```, it is the same if the direction changes.

    Sources:
        * [Investopedia](https://www.investopedia.com/articles/trading/09/range-bars.asp)

    Parameters:
        close (pd.Series): ```close``` Series
        size (float): Size of the bars. Default: 2% of the first ```close```

    Raises:
        MemoryError: If the bars need more memory than there is, because the
            size is much too small for the prices.

    Returns:
        (pd.DataFrame): A row for each new bar, with the index of the one that
            completed it, and 3 columns: open, close and direction, which is
            ```1``` or ```-1```
    """
    # Validate
    x, index, size = _close(close, size, 0.02)
    if x is None:
        return

    # Calculate
    # Three columns and two positions, that are copied once
    count = nb_count_range_bars(x, size)
    v_memory(count, 2 * 5 * 8, f"range_bars(size={size:g})")
    bars, opens, closes = nb_range_bars(x, size, int(count))
    data = {
        "open": opens, "close": closes, "direction": (closes > opens) * 2.0 - 1
    }
    return finish(data, f"RANGEBARS_{size:g}", "candle", index[bars])


@njit(cache=True)
def nb_count_range_bars(close, size):
    """Number of bars, without making them"""
    count = level = 0.0
    for i in range(1, close.size):
        distance = (close[i] - close[0]) / size - level
        steps = floor(abs(distance) + 1e-9)
        count, level = count + steps, level + copysign(steps, distance)
    return count


@njit(cache=True)
def nb_range_bars(close, size, columns):
    bars = zeros(columns, "int64")
    opens, closes = empty(columns), empty(columns)
    count, level = 0, 0.0  # The price is close[0] + level * size
    for i in range(1, close.size):
        distance = (close[i] - close[0]) / size - level
        # A bar that is only missing because of rounding is complete
        step = copysign(1.0, distance)
        for _ in range(int(floor(abs(distance) + 1e-9))):
            bars[count] = i
            opens[count] = close[0] + level * size
            closes[count] = close[0] + (level + step) * size
            count, level = count + 1, level + step
    return bars, opens, closes


def kagi(
    close: Series, reversal: IntFloat = None, **kwargs: DictLike
) -> DataFrame:
    """Kagi Chart

    Lines that go on as long as the price moves in the same direction. A new
    one starts when the price has turned by a certain amount.

    Sources:
        * [StockCharts](https://chartschool.stockcharts.com/table-of-contents/chart-analysis/chart-types/kagi-charts)
        * Steve Nison, "Beyond Candlesticks", 1994

    Parameters:
        close (pd.Series): ```close``` Series
        reversal (float): Amount for a new line. Default: 4% of the first
            ```close```

    Returns:
        (pd.DataFrame): A row for each complete line, with the index of the bar
            that started the next one, and 3 columns: open, close and
            direction, which is ```1``` or ```-1```
    """
    # Validate
    x, index, reversal = _close(close, reversal, 0.04)
    if x is None:
        return

    # Calculate
    bars, opens, closes = nb_kagi(x, reversal)
    data = {
        "open": opens, "close": closes, "direction": (closes > opens) * 2.0 - 1
    }
    return finish(data, f"KAGI_{reversal:g}", "candle", index[bars])


@njit(cache=True)
def nb_kagi(close, reversal):
    m = close.size
    bars, opens, closes = zeros(m, "int64"), empty(m), empty(m)
    count, direction = 0, 0
    start = extreme = close[0]
    for i in range(1, m):
        if direction == 0:
            if close[i] != start:
                direction = 1 if close[i] > start else -1
                extreme = close[i]
        elif (close[i] - extreme) * direction > 0:
            extreme = close[i]
        elif (extreme - close[i]) * direction >= reversal * (1 - 1e-12):
            bars[count], opens[count], closes[count] = i, start, extreme
            start, extreme = extreme, close[i]
            count, direction = count + 1, -direction
    return bars[:count], opens[:count], closes[:count]


def pnf(
    close: Series, box: IntFloat = None, reversal: Int = None,
    **kwargs: DictLike
) -> DataFrame:
    """Point and Figure Chart

    Columns of boxes: one of X as long as the price rises, and one of O as long
    as it falls. The next column starts when the price has turned by some boxes.

    Sources:
        * [StockCharts](https://chartschool.stockcharts.com/table-of-contents/chart-analysis/point-and-figure-charts)

    Parameters:
        close (pd.Series): ```close``` Series
        box (float): Size of the boxes. Default: 1% of the first ```close```
        reversal (int): Number of boxes for a new column. Default: ```3```

    Returns:
        (pd.DataFrame): A row for each complete column, with the index of the
            bar that started the next one, and 3 columns: high, low and
            direction, which is ```1``` for X or ```-1``` for O
    """
    # Validate
    x, index, box = _close(close, box, 0.01)
    if x is None:
        return
    reversal = int(v_pos_default(reversal, 3))

    # Calculate
    # 0.3 / 0.1 is a little less than 3
    boxes = floor(x / box + 1e-9)
    bars, tops, bottoms, directions = nb_pnf(boxes, reversal)
    data = {
        "high": tops * box, "low": bottoms * box, "direction": directions
    }
    return finish(data, f"PNF_{box:g}_{reversal}", "candle", index[bars])


@njit(cache=True)
def nb_pnf(boxes, reversal):
    m = boxes.size
    bars = zeros(m, "int64")
    tops, bottoms, directions = empty(m), empty(m), empty(m)
    count, direction = 0, 0.0
    top = bottom = boxes[0]
    for i in range(1, m):
        x = boxes[i]
        if direction == 0:
            if x != top:
                direction = 1.0 if x > top else -1.0
                top, bottom = max(top, x), min(bottom, x)
        elif direction > 0 and x > top:
            top = x
        elif direction < 0 and x < bottom:
            bottom = x
        elif (top - x if direction > 0 else x - bottom) >= reversal:
            bars[count], directions[count] = i, direction
            tops[count], bottoms[count] = top, bottom
            count, direction = count + 1, -direction
            if direction < 0:
                top, bottom = top - 1, x
            else:
                top, bottom = x, bottom + 1
    return bars[:count], tops[:count], bottoms[:count], directions[:count]


def line_break_bars(
    close: Series, lines: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Three Line Break Chart

    A new line if the close is beyond the last one, or if it breaks the
    extreme of the last three lines in the other direction.

    Sources:
        * [StockCharts](https://chartschool.stockcharts.com/table-of-contents/chart-analysis/chart-types/three-line-break-charts)
        * Steve Nison, "Beyond Candlesticks", 1994

    See Also:
        ```tlb``` for the direction on every bar

    Parameters:
        close (pd.Series): ```close``` Series
        lines (int): Number of lines that have to be broken. Default: ```3```

    Returns:
        (pd.DataFrame): A row for each line, with the index of its bar, and 3
            columns: open, close and direction, which is ```1``` or ```-1```
    """
    # Validate
    lines = int(v_pos_default(lines, 3))
    data, index = _prices(close)
    if data is None:
        return

    # Calculate
    bars, opens, closes = nb_line_break(data[0], lines)
    data = {
        "open": opens, "close": closes, "direction": (closes > opens) * 2.0 - 1
    }
    return finish(data, f"LINEBREAK_{lines}", "candle", index[bars])


@njit(cache=True)
def nb_line_break(close, lines):
    m = close.size
    bars, opens, closes = zeros(m, "int64"), empty(m), empty(m)
    count, last = 0, close[0]
    for i in range(1, m):
        first = max(count - lines, 0)
        highest = lowest = last
        for k in range(first, count):
            highest = max(highest, opens[k], closes[k])
            lowest = min(lowest, opens[k], closes[k])
        # The last line ends at one of the two
        if close[i] > highest or close[i] < lowest:
            bars[count], opens[count], closes[count] = i, last, close[i]
            count, last = count + 1, close[i]
    return bars[:count], opens[:count], closes[:count]
