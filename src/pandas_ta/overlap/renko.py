# -*- coding: utf-8 -*-
# Adapted from Stock Indicators for .NET (Apache License 2.0), rewritten in Python
# with changes. See THIRD_PARTY_LICENSES.
from decimal import Decimal

from numba import njit
from numpy import array, empty
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import v_bool, v_pos_default, v_series
from pandas_ta.utils._result import finish
from pandas_ta.utils._windows import v_sizes



@njit(cache=True)
def nb_renko(high, low, close, volume, first, brick, wicks, columns):
    """Bricks: the position of the bar, open, high, low, close, volume and
    direction. Without ```columns``` it only counts them."""
    result = empty((columns, 7))
    top = bottom = first
    highest, lowest, total = -1e308, 1e308, 0.0
    count = 0
    for i in range(1, close.size):
        if close[i] != close[i]:
            continue
        highest, lowest = max(highest, high[i]), min(lowest, low[i])
        total += volume[i]
        if wicks:
            up, down = (high[i] - top) / brick, (bottom - low[i]) / brick
            if up < down:
                up = 0.0
            else:
                down = 0.0
        else:
            up, down = (close[i] - top) / brick, (bottom - close[i]) / brick
        # A brick that is only missing because of rounding is complete
        n = int(max(up, down) + 1e-9)
        if n <= 0:
            continue
        direction = 1 if up > down else -1
        for _ in range(n):
            open_ = top if direction > 0 else bottom
            end = open_ + direction * brick
            if columns > 0:
                result[count] = array([
                    i, open_, highest, lowest, end, total / n, direction
                ])
            count += 1
            top, bottom = max(open_, end), min(open_, end)
        highest, lowest, total = -1e308, 1e308, 0.0
    return result, count


def renko(
    high: Series, low: Series, close: Series, volume: Series = None,
    brick: IntFloat = None, length: Int = None, wicks: bool = None,
    **kwargs: DictLike
) -> DataFrame:
    """Renko Chart

    Bricks of the same size instead of bars. There is a new brick whenever the
    price moves by its size, so there is no time in it, and small movements do
    not appear.

    Sources:
        * [stockcharts](https://chartschool.stockcharts.com/table-of-contents/chart-analysis/chart-types/renko-charts)
        * [Stock Indicators](https://dotnet.stockindicators.dev/indicators/Renko/)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        volume (pd.Series): Optional ```volume``` Series. Default: ```None```
        brick (float): Size of the bricks. Default: the last ```atr```
        length (int): Period of the ```atr```. Default: ```14```
        wicks (bool): Use the high and the low to complete bricks, instead of
            the close. Default: ```False```

    Returns:
        (pd.DataFrame): A row for each brick, with the index of the bar that
            completed it, and 6 columns: open, high, low, close, volume and
            direction, which is ```1``` or ```-1```. The high and the low are
            the ones of the bars since the previous brick.

    Warning:
        It is not a Time ```Series``` with the index of the DataFrame, so it
        can not be appended to it.

    Danger: Possible Data Leak
        The default size depends on the last bar. Select a ```brick``` for a
        backtest.
    """
    # Validate
    length = v_pos_default(length, 14)
    brick = v_pos_default(brick, 0)
    _length = 2 if brick > 0 else length + 1
    high = v_series(high, _length)
    low = v_series(low, _length)
    close = v_series(close, _length)
    if volume is not None:
        volume = v_series(volume, _length)

    if high is None or low is None or close is None or close.count() == 0:
        return

    wicks = v_bool(wicks, False)

    # Calculate
    if brick <= 0:
        from pandas_ta.volatility.atr import atr  # Volatility uses overlap
        average = atr(high, low, close, length=length)
        if average is None:
            return
        brick = average.iloc[-1]
        if not brick > 0:
            return
    brick = float(brick)
    if not (high.max() - low.min()) / brick < 1_000_000:
        return  # The bricks are much too small

    first = int(close.notna().to_numpy().argmax())
    bars = [x.to_numpy()[first:] for x in (high, low, close)]
    bars.append(0 * bars[2] if volume is None else volume.to_numpy()[first:])
    v_sizes(bars[2], *bars)

    # The first price is rounded: to 250 if the size is 2.5
    decimals = max(-Decimal(str(brick)).as_tuple().exponent - 1, 0)
    start = round(float(bars[2][0]), decimals)
    _, count = nb_renko(*bars, start, brick, wicks, 0)
    result, _ = nb_renko(*bars, start, brick, wicks, count)

    # Name and Category
    names = ["open", "high", "low", "close", "volume", "direction"]
    index = close.index[first + result[:, 0].astype(int)]
    return finish(
        {x: result[:, i + 1] for i, x in enumerate(names)},
        f"RENKO_{brick:g}", "overlap", index
    )
