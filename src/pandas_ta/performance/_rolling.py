# -*- coding: utf-8 -*-
# Adapted from Wickra (MIT License), rewritten in Python with changes. See
# THIRD_PARTY_LICENSES.
"""Performance of each window, for prices or the returns of a strategy"""
from numba import njit
from numpy import arange, empty, floor, full, isnan, maximum, minimum, nan, sqrt, where
from pandas import DataFrame, Series
from pandas_ta._typing import Array, DictLike, Int, IntFloat, List
from pandas_ta.utils import v_bool, v_lowerbound, v_pos_default, v_scalar
from pandas_ta.utils._arrays import (
    deviation,
    divide,
    quantile,
    shift,
    sma,
    total,
    v_arrays
)
from pandas_ta.utils._result import finish
from pandas_ta.utils._windows import nb_slide

__all__ = [
    "avgdd",
    "burke",
    "calmar",
    "common_sense",
    "cvar",
    "dd_duration",
    "expectancy",
    "gain_loss",
    "gain_pain",
    "info_ratio",
    "kelly",
    "kratio",
    "m2",
    "martin",
    "omega",
    "pain",
    "profit_factor",
    "recovery",
    "rolling_alpha",
    "running_dd",
    "sterling",
    "tail_ratio",
    "treynor",
    "upside_potential",
    "value_at_risk",
    "win_rate",
]


def _returns(length: Int, returns: bool, *series: Series) -> List[Array] | None:
    """The returns of each Series, or the values if they are returns"""
    returns = v_bool(returns, False)
    arrays = v_arrays(length if returns else length + 1, *series)
    if arrays is None or returns:
        return arrays
    return [divide(x, shift(x)) - 1 for x in arrays]


def _positive(x: Array) -> Array:
    """Without values that are not above zero"""
    return where(x > 0, x, nan)


@njit(cache=True)
def nb_drawdowns(x, n):
    """For the equity curve of each window: largest, sum, and sum of squares of
    the drawdown of each bar, then number, sum, and sum of squares of the
    depth of each decline"""
    m = x.size
    result = full((6, m), nan)
    for i in range(n - 1, m):
        equity = peak = trough = 1.0
        largest = bars = bars2 = count = depths = depths2 = 0.0
        for j in range(i - n + 1, i + 1):
            equity *= 1 + x[j]
            if equity >= peak:
                if trough < peak:
                    depth = (peak - trough) / peak
                    count += 1
                    depths += depth
                    depths2 += depth * depth
                peak = trough = equity
            else:
                trough = min(trough, equity)
                drawdown = (peak - equity) / peak
                largest = max(largest, drawdown)
                bars += drawdown
                bars2 += drawdown * drawdown
        if isnan(equity):
            continue
        if trough < peak:
            depth = (peak - trough) / peak
            count += 1
            depths += depth
            depths2 += depth * depth
        result[0, i], result[1, i], result[2, i] = largest, bars, bars2
        result[3, i], result[4, i], result[5, i] = count, depths, depths2
    return result


def avgdd(
    close: Series, length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Rolling Average Drawdown

    The average depth of the declines in each window, as a fraction of the
    peak before each of them.

    Sources:
        * Carl Bacon, "Practical Portfolio Performance Measurement and Attribution"

    Parameters:
        close (pd.Series): ```close``` Series, or the equity
        length (int): The period. Default: ```20```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    length = v_lowerbound(length, 1, 20)
    x = _returns(length - 1, False, close)
    if x is None:
        return

    _, _, _, count, depths, _ = nb_drawdowns(x[0], length - 1)
    return finish(
        divide(depths, count, 0), f"AVGDD_{length}", "performance",
        close.index, offset, kwargs
    )


def pain(
    close: Series, length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Pain Index

    Thomas Becker's average drawdown of all the bars of each window, as a
    fraction of the peak. It includes the bars without a drawdown.

    Sources:
        * Thomas Becker, Zephyr Associates, "The Zephyr Pain Index and Pain Ratio"

    Parameters:
        close (pd.Series): ```close``` Series, or the equity
        length (int): The period. Default: ```20```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    length = v_lowerbound(length, 1, 20)
    x = _returns(length - 1, False, close)
    if x is None:
        return

    bars = nb_drawdowns(x[0], length - 1)[1]
    return finish(
        bars / length, f"PAIN_{length}", "performance", close.index, offset, kwargs
    )


@njit(cache=True)
def nb_running_drawdown(x):
    """Drawdown, largest drawdown and bars since the peak"""
    m = x.size
    result = full((3, m), nan)
    peak, largest, bars = nan, 0.0, 0
    for i in range(m):
        if isnan(x[i]):
            continue
        if isnan(peak) or x[i] >= peak:
            peak, bars = x[i], 0
        else:
            bars += 1
        drawdown = (peak - x[i]) / peak if peak > 0 else 0.0
        largest = max(largest, drawdown)
        result[0, i], result[1, i], result[2, i] = drawdown, largest, bars
    return result


def running_dd(close: Series, offset: Int = None, **kwargs: DictLike) -> DataFrame:
    """Running Maximum Drawdown

    The largest drawdown from the first bar until each bar, and the drawdown
    of each bar, as a fraction of the peak. See also ```drawdown``` and
    ```maxdd```.

    Parameters:
        close (pd.Series): ```close``` Series, or the equity
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: largest and current drawdown
    """
    x = v_arrays(1, close)
    if x is None:
        return

    drawdown, largest, _ = nb_running_drawdown(x[0])
    data = {"RDDmax": largest, "RDD": drawdown}
    return finish(data, "RDD", "performance", close.index, offset, kwargs)


def dd_duration(close: Series, offset: Int = None, **kwargs: DictLike) -> Series:
    """Drawdown Duration

    The number of bars since the highest ```close```.

    Parameters:
        close (pd.Series): ```close``` Series, or the equity
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    x = v_arrays(1, close)
    if x is None:
        return

    bars = nb_running_drawdown(x[0])[2]
    return finish(bars, "DDD", "performance", close.index, offset, kwargs)


def recovery(close: Series, offset: Int = None, **kwargs: DictLike) -> Series:
    """Recovery Factor

    The return since the first bar divided by the largest drawdown since then.

    Parameters:
        close (pd.Series): ```close``` Series, or the equity
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is empty until there is a drawdown
    """
    x = v_arrays(2, close)
    if x is None:
        return

    x = x[0]
    largest = nb_running_drawdown(x)[1]
    valid = x[~isnan(x)]
    start = valid[0] if valid.size and valid[0] != 0 else nan
    return finish(
        divide(x / start - 1, largest), "RECOVERY", "performance",
        close.index, offset, kwargs
    )


def burke(
    close: Series, length: Int = None, returns: bool = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Burke Ratio

    The average return of each window divided by the root of the sum of the
    squares of its drawdowns, so that a few deep ones count more than many
    small ones.

    Sources:
        * Gibbons Burke, "A Sharper Sharpe Ratio", Futures Magazine, March 1994

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Number of returns. Default: ```20```
        returns (bool): ```close``` has returns, not prices. Default: ```False```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is empty if there is no drawdown
    """
    length = v_pos_default(length, 20)
    x = _returns(length, returns, close)
    if x is None:
        return

    depths2 = nb_drawdowns(x[0], length)[5]
    return finish(
        divide(sma(x[0], length), sqrt(depths2)), f"BURKE_{length}",
        "performance", close.index, offset, kwargs
    )


def sterling(
    close: Series, length: Int = None, returns: bool = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Sterling Ratio

    The average return of each window divided by the average depth of its
    drawdowns.

    Sources:
        * Deane Sterling Jones, 1981

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Number of returns. Default: ```20```
        returns (bool): ```close``` has returns, not prices. Default: ```False```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is empty if there is no drawdown
    """
    length = v_pos_default(length, 20)
    x = _returns(length, returns, close)
    if x is None:
        return

    _, _, _, count, depths, _ = nb_drawdowns(x[0], length)
    return finish(
        divide(sma(x[0], length), divide(depths, count, 0)),
        f"STERLING_{length}", "performance", close.index, offset, kwargs
    )


def calmar(
    close: Series, length: Int = None, returns: bool = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Rolling Calmar Ratio

    The average return of each window divided by its largest drawdown. It is
    not annualized.

    Sources:
        * Terry Young, "Calmar Ratio: A Smoother Tool", Futures Magazine, October 1991

    See Also:
        ```ta.calmar_ratio()``` for a whole Series

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Number of returns. Default: ```20```
        returns (bool): ```close``` has returns, not prices. Default: ```False```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is empty if there is no drawdown
    """
    length = v_pos_default(length, 20)
    x = _returns(length, returns, close)
    if x is None:
        return

    largest = nb_drawdowns(x[0], length)[0]
    return finish(
        divide(sma(x[0], length), largest), f"CALMAR_{length}", "performance",
        close.index, offset, kwargs
    )


def martin(
    close: Series, length: Int = None, returns: bool = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Martin Ratio

    Also known as Ulcer Performance Index: the average return of each window
    divided by its Ulcer Index, the root mean square of the drawdowns in
    percent.

    Sources:
        * Peter Martin and Byron McCann, "The Investor's Guide to Fidelity Funds", 1989

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Number of returns. Default: ```20```
        returns (bool): ```close``` has returns, not prices. Default: ```False```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is empty if there is no drawdown
    """
    length = v_pos_default(length, 20)
    x = _returns(length, returns, close)
    if x is None:
        return

    ulcer = 100 * sqrt(nb_drawdowns(x[0], length)[2] / length)
    return finish(
        divide(sma(x[0], length), ulcer), f"MARTIN_{length}", "performance",
        close.index, offset, kwargs
    )


def _gains(x: Array, n: Int) -> List[Array]:
    """Sum of the gains, sum of the losses, number of gains, and of losses"""
    missing = isnan(x)
    parts = maximum(x, 0), maximum(-x, 0), 1.0 * (x > 0), 1.0 * (x < 0)
    return [total(where(missing, nan, y), n) for y in parts]


def win_rate(
    close: Series, length: Int = None, returns: bool = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Win Rate

    The fraction of the returns of each window that are above zero.

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Number of returns. Default: ```20```
        returns (bool): ```close``` has returns, not prices. Default: ```False```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    length = v_pos_default(length, 20)
    x = _returns(length, returns, close)
    if x is None:
        return

    wins = _gains(x[0], length)[2]
    return finish(
        wins / length, f"WINRATE_{length}", "performance", close.index, offset, kwargs
    )


def expectancy(
    close: Series, length: Int = None, returns: bool = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Expectancy

    Van Tharp's average return of each window, as a multiple of the average
    loss.

    Sources:
        * Van K. Tharp, "Trade Your Way to Financial Freedom"

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Number of returns. Default: ```20```
        returns (bool): ```close``` has returns, not prices. Default: ```False```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is empty if there is no loss
    """
    length = v_pos_default(length, 20)
    x = _returns(length, returns, close)
    if x is None:
        return

    gain, loss, _, losses = _gains(x[0], length)
    return finish(
        divide((gain - loss) / length, divide(loss, losses)),
        f"EXPECTANCY_{length}", "performance", close.index, offset, kwargs
    )


def gain_loss(
    close: Series, length: Int = None, returns: bool = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Gain/Loss Ratio

    The average gain of each window divided by the average loss.

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Number of returns. Default: ```20```
        returns (bool): ```close``` has returns, not prices. Default: ```False```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is empty if there is no loss
    """
    length = v_pos_default(length, 20)
    x = _returns(length, returns, close)
    if x is None:
        return

    gain, loss, wins, losses = _gains(x[0], length)
    return finish(
        divide(divide(gain, wins, 0), divide(loss, losses)),
        f"GAINLOSS_{length}", "performance", close.index, offset, kwargs
    )


def gain_pain(
    close: Series, length: Int = None, returns: bool = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Gain to Pain Ratio

    Jack Schwager's sum of all the returns of each window divided by the sum
    of the losses.

    Sources:
        * Jack D. Schwager, "Hedge Fund Market Wizards", 2012

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Number of returns. Default: ```20```
        returns (bool): ```close``` has returns, not prices. Default: ```False```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is empty if there is no loss
    """
    length = v_pos_default(length, 20)
    x = _returns(length, returns, close)
    if x is None:
        return

    gain, loss, _, _ = _gains(x[0], length)
    return finish(
        divide(gain - loss, loss), f"GAINPAIN_{length}", "performance",
        close.index, offset, kwargs
    )


def profit_factor(
    close: Series, length: Int = None, returns: bool = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Profit Factor

    The sum of the gains of each window divided by the sum of the losses.

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Number of returns. Default: ```20```
        returns (bool): ```close``` has returns, not prices. Default: ```False```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is empty if there is no loss
    """
    length = v_pos_default(length, 20)
    x = _returns(length, returns, close)
    if x is None:
        return

    gain, loss, _, _ = _gains(x[0], length)
    return finish(
        divide(gain, loss), f"PF_{length}", "performance",
        close.index, offset, kwargs
    )


def omega(
    close: Series, length: Int = None, threshold: IntFloat = None,
    returns: bool = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Omega Ratio

    The sum of the returns above a threshold divided by the sum of those
    below it, relative to the threshold.

    Sources:
        * Con Keating and William F. Shadwick, "A Universal Performance Measure", 2002

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Number of returns. Default: ```20```
        threshold (float): Return per bar. Default: ```0```
        returns (bool): ```close``` has returns, not prices. Default: ```False```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is empty if no return is below the threshold
    """
    length = v_pos_default(length, 20)
    x = _returns(length, returns, close)
    if x is None:
        return

    threshold = v_scalar(threshold, 0)
    gain, loss, _, _ = _gains(x[0] - threshold, length)
    return finish(
        divide(gain, loss), f"OMEGA_{length}", "performance",
        close.index, offset, kwargs
    )


def upside_potential(
    close: Series, length: Int = None, mar: IntFloat = None,
    returns: bool = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Upside Potential Ratio

    The average return above the minimum acceptable return, divided by the
    downside deviation: the root mean square of the returns below it.

    Sources:
        * Frank Sortino, Robert van der Meer, Auke Plantinga, "The Dutch Triangle", 1999

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Number of returns. Default: ```20```
        mar (float): Minimum acceptable return per bar. Default: ```0```
        returns (bool): ```close``` has returns, not prices. Default: ```False```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is empty if no return is below ```mar```
    """
    length = v_pos_default(length, 20)
    x = _returns(length, returns, close)
    if x is None:
        return

    excess = x[0] - v_scalar(mar, 0)
    downside = sqrt(sma(minimum(excess, 0) ** 2, length))
    return finish(
        divide(sma(maximum(excess, 0), length), downside), f"UPR_{length}",
        "performance", close.index, offset, kwargs
    )


def kelly(
    close: Series, length: Int = None, returns: bool = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Kelly Criterion

    John Kelly's fraction of the capital with the largest growth, for the win
    rate and the average gain and loss of each window. It is negative if the
    returns are not favorable.

    Sources:
        * John L. Kelly Jr., "A New Interpretation of Information Rate", 1956

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Number of returns. Default: ```20```
        returns (bool): ```close``` has returns, not prices. Default: ```False```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is ```-1``` if there is no gain, and the win
            rate if there is no loss
    """
    length = v_pos_default(length, 20)
    x = _returns(length, returns, close)
    if x is None:
        return

    gain, loss, wins, losses = _gains(x[0], length)
    rate = wins / length
    payoff = divide(divide(gain, wins, 0), divide(loss, losses, 0), 0)
    result = rate - divide(1 - rate, payoff, 0)
    result = where((wins == 0) & (losses > 0), -1.0, result)
    return finish(
        result, f"KELLY_{length}", "performance", close.index, offset, kwargs
    )


def kratio(
    close: Series, length: Int = None, returns: bool = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """K-Ratio

    Lars Kestner's measure of how steadily the equity grows: the slope of a
    line through the sum of the returns, divided by the standard error of the
    slope.

    Sources:
        * Lars N. Kestner, "Quantitative Trading Strategies", 2003

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Number of returns, at least 3. Default: ```20```
        returns (bool): ```close``` has returns, not prices. Default: ```False```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is empty if the equity is a perfect line
    """
    length = v_lowerbound(length, 2, 20)
    x = _returns(length, returns, close)
    if x is None:
        return

    return finish(
        nb_kratio(x[0], length), f"KRATIO_{length}", "performance",
        close.index, offset, kwargs
    )


@njit(cache=True)
def nb_kratio(x, n):
    m = x.size
    result, curve = full(m, nan), empty(n)
    time = arange(n) - (n - 1) / 2
    sxx = (time ** 2).sum()
    for i in range(n - 1, m):
        equity = size = 0.0
        for j in range(n):
            equity += x[i - n + 1 + j]
            size += abs(equity)
            curve[j] = equity
        if isnan(equity):
            continue
        centered = curve - curve.mean()
        slope = (time * centered).sum() / sxx
        error = ((centered - slope * time) ** 2).sum()
        if error > (1e-14 * size) ** 2:
            result[i] = slope / sqrt(error / (n - 2) / sxx)
    return result


def m2(
    close: Series, length: Int = None, rf: IntFloat = None,
    benchmark_std: IntFloat = None, returns: bool = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """M2 Measure

    Franco and Leah Modigliani's return of each window if its risk was that of
    the benchmark: the risk-free return plus the Sharpe Ratio multiplied by
    the deviation of the benchmark.

    Sources:
        * Franco Modigliani and Leah Modigliani, "Risk-Adjusted Performance", 1997

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Number of returns. Default: ```20```
        rf (float): Risk-free return per bar. Default: ```0```
        benchmark_std (float): Standard deviation of the returns of the
            benchmark per bar. Default: ```0.01```
        returns (bool): ```close``` has returns, not prices. Default: ```False```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is empty where the deviation is zero
    """
    length = v_lowerbound(length, 1, 20)
    x = _returns(length, returns, close)
    if x is None:
        return

    rf = v_scalar(rf, 0)
    benchmark_std = v_pos_default(benchmark_std, 0.01)
    sharpe = (sma(x[0], length) - rf) / _positive(deviation(x[0], length, 1))
    return finish(
        rf + sharpe * benchmark_std, f"M2_{length}", "performance",
        close.index, offset, kwargs
    )


def value_at_risk(
    close: Series, length: Int = None, confidence: IntFloat = None,
    returns: bool = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Value at Risk

    The loss, as a positive fraction, that was only exceeded by a small part
    of the returns of each window: 5% of them with a confidence of 0.95.

    Sources:
        * [Wikipedia](https://en.wikipedia.org/wiki/Value_at_risk)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Number of returns. Default: ```100```
        confidence (float): Between 0 and 1. Default: ```0.95```
        returns (bool): ```close``` has returns, not prices. Default: ```False```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    length = v_pos_default(length, 100)
    x = _returns(length, returns, close)
    if x is None:
        return

    confidence = _confidence(confidence)
    value = quantile(x[0], length, 1 - confidence)
    return finish(
        maximum(-value, 0), f"VAR_{length}_{confidence}", "performance",
        close.index, offset, kwargs
    )


def _confidence(x: IntFloat) -> IntFloat:
    x = v_scalar(x, 0.95)
    return x if 0 < x < 1 else 0.95


def cvar(
    close: Series, length: Int = None, confidence: IntFloat = None,
    returns: bool = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Conditional Value at Risk

    Also known as Expected Shortfall: the average loss, as a positive
    fraction, of the worst returns of each window: the worst 5% of them with a
    confidence of 0.95. See also ```value_at_risk```.

    Sources:
        * [Wikipedia](https://en.wikipedia.org/wiki/Expected_shortfall)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Number of returns. Default: ```100```
        confidence (float): Between 0 and 1. Default: ```0.95```
        returns (bool): ```close``` has returns, not prices. Default: ```False```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    length = v_pos_default(length, 100)
    x = _returns(length, returns, close)
    if x is None:
        return

    confidence = _confidence(confidence)
    worst = max(int(floor((1 - confidence) * length + 1e-9)), 1)
    return finish(
        maximum(-nb_tail(x[0], length, worst), 0), f"CVAR_{length}_{confidence}",
        "performance", close.index, offset, kwargs
    )


@njit(cache=True)
def nb_tail(x, n, worst):
    """Average of the ```worst``` smallest values of each window"""
    m = x.size
    result = full(m, nan)
    ordered, size = empty(n), 0
    for i in range(m):
        size = nb_slide(ordered, size, x[i - n] if i >= n else nan, x[i])
        if size == n:
            result[i] = ordered[:worst].mean()
    return result


def tail_ratio(
    close: Series, length: Int = None, returns: bool = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Tail Ratio

    The 95th percentile of the returns of each window divided by the size of
    the 5th percentile. Above ```1``` the best returns are larger than the
    worst ones.

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Number of returns. Default: ```100```
        returns (bool): ```close``` has returns, not prices. Default: ```False```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    length = v_pos_default(length, 100)
    x = _returns(length, returns, close)
    if x is None:
        return

    return finish(
        _tail_ratio(x[0], length), f"TAIL_{length}", "performance",
        close.index, offset, kwargs
    )


def _tail_ratio(x: Array, n: Int) -> Array:
    return divide(quantile(x, n, 0.95), abs(quantile(x, n, 0.05)))


def common_sense(
    close: Series, length: Int = None, returns: bool = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Common Sense Ratio

    Laurent Bernut's ```profit_factor``` multiplied by the ```tail_ratio```.

    Sources:
        * Laurent Bernut, "Algorithmic Short Selling with Python", 2021

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Number of returns. Default: ```100```
        returns (bool): ```close``` has returns, not prices. Default: ```False```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is empty if there is no loss
    """
    length = v_pos_default(length, 100)
    x = _returns(length, returns, close)
    if x is None:
        return

    gain, loss, _, _ = _gains(x[0], length)
    return finish(
        divide(gain, loss) * _tail_ratio(x[0], length), f"CSR_{length}",
        "performance", close.index, offset, kwargs
    )


# Compared with a benchmark
def _moments(a: Array, b: Array, n: Int) -> List[Array]:
    """Averages, and beta of ```a```, for the bars where both have a value"""
    a, b = where(isnan(b), nan, a), where(isnan(a), nan, b)
    pair = Series(a).rolling(n), Series(b)
    covariance = pair[0].cov(pair[1], ddof=0).to_numpy()
    variance = pair[1].rolling(n).var(ddof=0).to_numpy()
    return [sma(a, n), sma(b, n), covariance / _positive(variance)]


def rolling_alpha(
    close: Series, benchmark: Series, length: Int = None, rf: IntFloat = None,
    returns: bool = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Rolling Alpha

    Michael Jensen's average return per bar above what the CAPM expects for
    the ```beta``` of each window.

    Sources:
        * Michael C. Jensen, "The Performance of Mutual Funds in the Period 1945-1964", 1968

    See Also:
        ```ta.jensens_alpha()``` for a whole Series

    Parameters:
        close (pd.Series): ```close``` Series
        benchmark (pd.Series): ```close``` of the benchmark
        length (int): Number of returns. Default: ```20```
        rf (float): Risk-free return per bar. Default: ```0```
        returns (bool): Both have returns, not prices. Default: ```False```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is empty if the benchmark does not change
    """
    length = v_lowerbound(length, 1, 20)
    x = _returns(length, returns, close, benchmark)
    if x is None:
        return

    rf = v_scalar(rf, 0)
    mean, market, beta = _moments(*x, length)
    return finish(
        mean - (rf + beta * (market - rf)), f"ALPHA_{length}", "performance",
        close.index, offset, kwargs
    )


def treynor(
    close: Series, benchmark: Series, length: Int = None, rf: IntFloat = None,
    returns: bool = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Treynor Ratio

    Jack Treynor's average return per bar above the risk-free one, divided by
    the ```beta``` of each window.

    Sources:
        * Jack L. Treynor, "How to Rate Management of Investment Funds", 1965

    Parameters:
        close (pd.Series): ```close``` Series
        benchmark (pd.Series): ```close``` of the benchmark
        length (int): Number of returns. Default: ```20```
        rf (float): Risk-free return per bar. Default: ```0```
        returns (bool): Both have returns, not prices. Default: ```False```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is empty if beta is zero
    """
    length = v_lowerbound(length, 1, 20)
    x = _returns(length, returns, close, benchmark)
    if x is None:
        return

    mean, _, beta = _moments(*x, length)
    return finish(
        divide(mean - v_scalar(rf, 0), beta), f"TREYNOR_{length}",
        "performance", close.index, offset, kwargs
    )


def info_ratio(
    close: Series, benchmark: Series, length: Int = None,
    returns: bool = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Information Ratio

    The average difference between the returns and those of the benchmark,
    divided by the standard deviation of the difference.

    Sources:
        * William F. Sharpe, "The Sharpe Ratio", 1994

    Parameters:
        close (pd.Series): ```close``` Series
        benchmark (pd.Series): ```close``` of the benchmark
        length (int): Number of returns. Default: ```20```
        returns (bool): Both have returns, not prices. Default: ```False```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is empty where the deviation is zero
    """
    length = v_lowerbound(length, 1, 20)
    x = _returns(length, returns, close, benchmark)
    if x is None:
        return

    active = x[0] - x[1]
    return finish(
        sma(active, length) / _positive(deviation(active, length, 1)),
        f"IR_{length}", "performance", close.index, offset, kwargs
    )
