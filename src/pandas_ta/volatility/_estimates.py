# -*- coding: utf-8 -*-
# Adapted from Wickra (MIT License), rewritten in Python with changes. See
# THIRD_PARTY_LICENSES.
"""Volatility estimates from the R community"""
from numba import njit
from numpy import (
    empty,
    full,
    isnan,
    log,
    maximum,
    minimum,
    nan,
    pi,
    searchsorted,
    sqrt,
    where
)
from pandas import DataFrame, Series
from pandas_ta._typing import Array, DictLike, Int, IntFloat
from pandas_ta.utils import v_lowerbound, v_pos_default
from pandas_ta.utils._arrays import (
    deviation,
    divide,
    ema,
    highest,
    log_ratio,
    lowest,
    nb_ema,
    quantile,
    shift,
    sma,
    total,
    v_arrays
)
from pandas_ta.utils._result import finish
from pandas_ta.utils._windows import nb_slide

__all__ = [
    "bpv",
    "ewma_vol",
    "garch",
    "garman_klass",
    "jump",
    "parkinson",
    "realized_vol",
    "vol_cone",
    "vol_regime",
    "vov",
    "vratio",
    "yang_zhang",
]


def bpv(
    close: Series, length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Bipower Variation

    Ole Barndorff-Nielsen and Neil Shephard's variance of the period that
    ignores jumps: it multiplies the size of each log return by the one of the
    previous bar.

    Sources:
        * Ole E. Barndorff-Nielsen and Neil Shephard, "Power and Bipower
          Variation with Stochastic Volatility and Jumps", 2004

    See Also:
        ```realized_vol```

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. The variance of the whole period, not annualized
    """
    # Validate
    length = v_lowerbound(length, 1, 20)
    data = v_arrays(length+1, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    size = abs(_log_return(c))

    # Offset, Fill, Name and Category
    return finish(
        pi / 2 * total(size * shift(size), length - 1), f"BPV_{length}",
        "volatility", close.index, offset, kwargs
    )


def _log_return(x: Array) -> Array:
    x = where(x > 0, x, nan)
    return log(x / shift(x))


def realized_vol(
    close: Series, length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Realized Volatility

    The square root of the sum of the squares of the log returns of the period.

    Sources:
        * Torben G. Andersen, Tim Bollerslev, Francis X. Diebold, Paul
          Labys, "Modeling and Forecasting Realized Volatility", 2003

    See Also:
        ```hvol```

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is for the whole period, not annualized
    """
    # Validate
    length = v_pos_default(length, 20)
    data = v_arrays(length+1, close)
    if data is None:
        return

    # Calculate
    c = data[0]

    # Offset, Fill, Name and Category
    return finish(
        sqrt(total(_log_return(c) ** 2, length)), f"RV_{length}", "volatility",
        close.index, offset, kwargs
    )


def ewma_vol(
    close: Series, decay: IntFloat = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """EWMA Volatility

    The volatility of J. P. Morgan's RiskMetrics: the root of an exponential
    average of the squares of the log returns.

    Sources:
        * J. P. Morgan, "RiskMetrics - Technical Document", 1996

    Parameters:
        close (pd.Series): ```close``` Series
        decay (float): Weight of the previous variance, less than 1. Default:
            ```0.94```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is per bar, not annualized
    """
    # Validate
    decay = v_pos_default(decay, 0.94)
    data = v_arrays(2, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    decay = decay if decay < 1 else 0.94
    variance = nb_ema(_log_return(c) ** 2, 1, 1 - decay)

    # Offset, Fill, Name and Category
    return finish(
        sqrt(variance), f"EWMAVOL_{decay}", "volatility", close.index, offset,
        kwargs
    )


def garch(
    close: Series, omega: IntFloat = None, alpha: IntFloat = None,
    beta: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """GARCH(1,1) Volatility

    Tim Bollerslev's conditional volatility with the given coefficients: the
    forecast for each bar from the previous return and the previous variance.
    The coefficients are not estimated, since this would need the later bars.

    Sources:
        * Tim Bollerslev, "Generalized Autoregressive Conditional
          Heteroskedasticity", 1986

    Parameters:
        close (pd.Series): ```close``` Series
        omega (float): Constant part of the variance per bar. Default:
            ```2e-06```
        alpha (float): Weight of the square of the previous log return.
            Default: ```0.1```
        beta (float): Weight of the previous variance. alpha + beta must be
            less than 1. Default: ```0.88```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is per bar, not annualized
    """
    # Validate
    omega = v_pos_default(omega, 2e-06)
    alpha = v_pos_default(alpha, 0.1)
    beta = v_pos_default(beta, 0.88)
    data = v_arrays(2, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    if alpha + beta >= 1:
        alpha, beta = 0.1, 0.88
    result = nb_garch(_log_return(c), omega, alpha, beta)

    # Offset, Fill, Name and Category
    return finish(
        result, f"GARCH_{omega}_{alpha}_{beta}", "volatility", close.index,
        offset, kwargs
    )


@njit(cache=True)
def nb_garch(returns, omega, alpha, beta):
    result = full(returns.size, nan)
    variance = omega / (1 - alpha - beta)
    for i in range(returns.size):
        if isnan(returns[i]):
            continue
        result[i] = sqrt(variance)
        variance = omega + alpha * returns[i] ** 2 + beta * variance
    return result


def garman_klass(
    open_: Series, high: Series, low: Series, close: Series,
    length: Int = None, annualization: IntFloat = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Garman-Klass Volatility

    The annualized volatility estimated from the prices of each bar. It needs
    less bars than the one of the closes, but it ignores gaps and assumes that
    there is no trend.

    Sources:
        * Mark B. Garman and Michael J. Klass, "On the Estimation of
          Security Price Volatilities from Historical Data", 1980

    See Also:
        ```parkinson```, ```rogerssatchell``` and ```yang_zhang```

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        annualization (float): Bars per year. Default: ```252```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is a percentage, like ```hvol```
    """
    # Validate
    length = v_pos_default(length, 20)
    annualization = v_pos_default(annualization, 252)
    data = v_arrays(length, open_, high, low, close)
    if data is None:
        return

    # Calculate
    o, h, l, c = data
    variance = 0.5 * log_ratio(h, l) ** 2 \
        - (2 * log(2) - 1) * log_ratio(c, o) ** 2
    average = maximum(sma(variance, length), 0)

    # Offset, Fill, Name and Category
    return finish(
        100 * sqrt(annualization * average), f"GKV_{length}", "volatility",
        open_.index, offset, kwargs
    )


def parkinson(
    high: Series, low: Series, length: Int = None, annualization: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Parkinson Volatility

    Michael Parkinson's annualized volatility estimated from the range of each
    bar. It ignores gaps and assumes that there is no trend.

    Sources:
        * Michael Parkinson, "The Extreme Value Method for Estimating the
          Variance of the Rate of Return", 1980

    See Also:
        ```garman_klass```, ```rogerssatchell``` and ```yang_zhang```

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        length (int): The period. Default: ```20```
        annualization (float): Bars per year. Default: ```252```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is a percentage, like ```hvol```
    """
    # Validate
    length = v_pos_default(length, 20)
    annualization = v_pos_default(annualization, 252)
    data = v_arrays(length, high, low)
    if data is None:
        return

    # Calculate
    h, l = data
    average = sma(log_ratio(h, l) ** 2, length) / (4 * log(2))

    # Offset, Fill, Name and Category
    return finish(
        100 * sqrt(annualization * average), f"PARKV_{length}", "volatility",
        high.index, offset, kwargs
    )


def yang_zhang(
    open_: Series, high: Series, low: Series, close: Series,
    length: Int = None, annualization: IntFloat = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Yang-Zhang Volatility

    Dennis Yang and Qiang Zhang's annualized volatility from the gaps, the
    changes from open to close, and the ```rogerssatchell``` volatility. It is
    correct also if there are gaps and a trend.

    Sources:
        * Dennis Yang and Qiang Zhang, "Drift-Independent Volatility
          Estimation Based on High, Low, Open, and Close Prices", 2000

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        annualization (float): Bars per year. Default: ```252```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is a percentage, like ```hvol```
    """
    # Validate
    length = v_lowerbound(length, 1, 20)
    annualization = v_pos_default(annualization, 252)
    data = v_arrays(length+1, open_, high, low, close)
    if data is None:
        return

    # Calculate
    o, h, l, c = data
    gap, move = log_ratio(o, shift(c)), log_ratio(c, o)
    inside = log_ratio(h, c) * log_ratio(h, o) \
        + log_ratio(l, c) * log_ratio(l, o)
    inside = where(isnan(gap), nan, inside)
    move = where(isnan(gap), nan, move)
    k = 0.34 / (1.34 + (length + 1) / (length - 1))
    variance = deviation(gap, length, 1) ** 2 \
        + k * deviation(move, length, 1) ** 2 \
        + (1 - k) * maximum(sma(inside, length), 0)

    # Offset, Fill, Name and Category
    return finish(
        100 * sqrt(annualization * variance), f"YZV_{length}", "volatility",
        open_.index, offset, kwargs
    )


def jump(
    close: Series, length: Int = None, threshold: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Jump Indicator

    1 or -1 if the log return is some standard deviations above or below the
    average of the previous bars, and otherwise 0.

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Number of the previous returns. Default: ```20```
        threshold (float): The number of deviations. Default: ```3.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_lowerbound(length, 1, 20)
    threshold = v_pos_default(threshold, 3.0)
    data = v_arrays(length+2, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    returns = _log_return(c)
    distance = returns - shift(sma(returns, length))
    limit = threshold * shift(deviation(returns, length, 1))
    result = 1.0 * (distance > limit) - 1.0 * (distance < -limit)
    result = where(isnan(distance + limit) | (limit == 0), 0 * distance, result)

    # Offset, Fill, Name and Category
    return finish(
        result, f"JUMP_{length}_{threshold}", "volatility", close.index,
        offset, kwargs
    )


def vol_regime(
    close: Series, length: Int = None, lookback: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Volatility Regime

    1 if the volatility is above the upper quartile of its past values, -1 if
    it is below the lower quartile, and otherwise 0.

    See Also:
        ```vol_cone```

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Number of returns for the volatility. Default: ```20```
        lookback (int): Number of volatilities to compare with. Default:
            ```100```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_lowerbound(length, 1, 20)
    lookback = v_lowerbound(lookback, 1, 100)
    data = v_arrays(length+lookback, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    std = deviation(_log_return(c), length, 1)
    low, high = quantile(std, lookback, 0.25), quantile(std, lookback, 0.75)
    result = 1.0 * (std > high) - 1.0 * (std < low)

    # Offset, Fill, Name and Category
    return finish(
        where(isnan(low), nan, result), f"VOLREG_{length}_{lookback}",
        "volatility", close.index, offset, kwargs
    )


def vol_cone(
    close: Series, length: Int = None, lookback: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Volatility Cone

    Galen Burghardt and Morton Lane's comparison of the current volatility with
    the lowest, median and highest one of the past.

    Sources:
        * Galen Burghardt and Morton Lane, "How to Tell if Options Are
          Cheap", Journal of Portfolio Management, 1990

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Number of returns for the volatility. Default: ```20```
        lookback (int): Number of volatilities to compare with. Default:
            ```100```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 5 columns: current, lowest, median and highest
            volatility per bar, and the percentage of the past values that are
            not above the current one
    """
    # Validate
    length = v_lowerbound(length, 1, 20)
    lookback = v_pos_default(lookback, 100)
    data = v_arrays(length+lookback, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    std = deviation(_log_return(c), length, 1)
    middle = quantile(std, lookback, 0.5)
    current = where(isnan(middle), nan, std)
    _props = f"_{length}_{lookback}"

    # Offset, Fill, Name and Category
    data = {
        f"VCONE{_props}": current,
        f"VCONEl{_props}": lowest(std, lookback),
        f"VCONEm{_props}": middle,
        f"VCONEh{_props}": highest(std, lookback),
        f"VCONEp{_props}": nb_not_above(std, lookback)
    }
    return finish(data, f"VCONE{_props}", "volatility", close.index, offset, kwargs)


@njit(cache=True)
def nb_not_above(x, n):
    result = full(x.size, nan)
    ordered, size = empty(n), 0
    for i in range(x.size):
        size = nb_slide(ordered, size, x[i - n] if i >= n else nan, x[i])
        if size == n:
            result[i] = 100 * searchsorted(ordered, x[i], "right") / n
    return result


def vov(
    close: Series, length: Int = None, lookback: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Volatility of Volatility

    The standard deviation of the volatility of the period.

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Number of returns for the volatility. Default: ```20```
        lookback (int): Number of volatilities. Default: ```20```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_lowerbound(length, 1, 20)
    lookback = v_lowerbound(lookback, 1, 20)
    data = v_arrays(length+lookback, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    std = deviation(_log_return(c), length, 1)

    # Offset, Fill, Name and Category
    return finish(
        deviation(std, lookback, 1), f"VOV_{length}_{lookback}", "volatility",
        close.index, offset, kwargs
    )


def vratio(
    high: Series, low: Series, close: Series, length: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Volatility Ratio

    Jack Schwager's true range of each bar divided by its average until the
    previous bar. Values above 2 are wide-ranging days, which can be the start
    of a new trend.

    Sources:
        * Jack D. Schwager, "Technical Analysis", 1996

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): Bars of the exponential average. Default: ```14```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column

    Note:
        It can be very large after bars without a range, because the average
        is close to zero then.
    """
    # Validate
    length = v_pos_default(length, 14)
    data = v_arrays(length+2, high, low, close)
    if data is None:
        return

    # Calculate
    h, l, c = data
    ranges = maximum(h, shift(c)) - minimum(l, shift(c))
    average = ema(ranges, length)
    # Long after the last range, its rest in the average is not a range
    average[average <= 1e-12 * abs(c)] = 0.0

    # Offset, Fill, Name and Category
    return finish(
        divide(ranges, shift(average)), f"VRATIO_{length}",
        "volatility", high.index, offset, kwargs
    )
