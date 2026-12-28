# -*- coding: utf-8 -*-
"""Performance measures

A single number for a whole Series of prices or returns. Missing values are
skipped, and the result is ```None``` if there is not enough data.
"""
from numpy import log, sqrt
from pandas import DatetimeIndex, Series, Timedelta, concat
from pandas_ta._polars import with_polars
from pandas_ta._typing import Dict, Float, Int, IntFloat, Union
from pandas_ta.maps import RATE
from pandas_ta.performance import drawdown, log_return, percent_return
from pandas_ta.utils._inputs import with_inputs
from pandas_ta.utils import (
    linear_regression,
    total_time,
    v_bool,
    v_choice,
    v_pos_default,
    v_scalar,
    v_series,
    v_str
)

__all__ = [
    "cagr",
    "calmar_ratio",
    "downside_deviation",
    "jensens_alpha",
    "log_max_drawdown",
    "max_drawdown",
    "optimal_leverage",
    "pure_profit_score",
    "sharpe_ratio",
    "sortino_ratio",
]



def _values(series: Series, length: Int = 2) -> Series:
    """The known values, or None if they are less than ```length``` or if they
    are all from the same time"""
    series = v_series(series)
    if series is None:
        return
    series = series.dropna()
    if series.size < length or series.index[0] == series.index[-1]:
        return
    return series


def _years(series: Series) -> Float:
    """The number of years, or None without dates"""
    if isinstance(series.index, DatetimeIndex):
        years = total_time(series, "years")
        return years if years > 0 else None


def _returns(close: Series, use_log: bool) -> Series:
    use_log = v_bool(use_log, False)
    returns = log_return(close) if use_log else percent_return(close)
    return returns.iloc[1:]


def _bars_per_year(returns: Series) -> Float:
    years = _years(returns)
    return (returns.size - 1) / years if years else None


def cagr(close: Series) -> Float:
    """Compounded Annual Growth Rate

    Parameters:
        close (pd.Series): ```close``` Series with a DatetimeIndex

    Example:
        ```py
        result = ta.cagr(df.close)
        ```
    """
    close = _values(close)
    if close is None:
        return
    years = _years(close)
    if years is None:
        return
    return float((close.iloc[-1] / close.iloc[0]) ** (1 / years) - 1)


def max_drawdown(
    close: Series, method: str = None, all_methods: bool = False
) -> Union[Float, Dict[str, Float]]:
    """Maximum Drawdown

    The largest decrease from a previous high.

    Parameters:
        close (pd.Series): ```close``` Series
        method (str): ```"dollar"```, ```"percent"``` or ```"log"```.
            Default: ```"dollar"```
        all_methods (bool): Return a dict with all of them.
            Default: ```False```
    """
    close = _values(close)
    if close is None:
        return
    largest = drawdown(close).max()
    result = {
        "dollar": float(largest.iloc[0]),
        "percent": float(largest.iloc[1]),
        "log": float(largest.iloc[2])
    }
    if v_bool(all_methods, False):
        return result
    return result[v_choice(method, "dollar", (*result,))]


def log_max_drawdown(close: Series) -> Float:
    """Log Max Drawdown

    The log return of the whole period less the largest log drawdown.

    Parameters:
        close (pd.Series): ```close``` Series
    """
    close = _values(close)
    if close is None:
        return
    total = log(close.iloc[-1]) - log(close.iloc[0])
    return float(total - max_drawdown(close, method="log"))


def calmar_ratio(
    close: Series, method: str = None, years: IntFloat = None
) -> Float:
    """Calmar Ratio

    The annual growth rate divided by the maximum drawdown.

    Parameters:
        close (pd.Series): ```close``` Series with a DatetimeIndex
        method (str): See ```max_drawdown```. Default: ```"percent"```
        years (float): Only use the last years. Default: ```3```
    """
    close = _values(close)
    if close is None or _years(close) is None:
        return
    years = v_pos_default(years, 3)
    start = close.index[-1] - Timedelta(days=365.25 * years)
    close = close[close.index > start]

    growth = cagr(close)
    drop = max_drawdown(close, method=v_str(method, "percent"))
    if growth is None or not drop:
        return
    return float(growth / drop)


def downside_deviation(
    returns: Series, benchmark_rate: IntFloat = None
) -> Float:
    """Downside Deviation

    The annualized deviation of only the returns below a benchmark rate.

    Parameters:
        returns (pd.Series): Returns, with a DatetimeIndex
        benchmark_rate (float): Annual rate. Default: ```0```
    """
    returns = _values(returns)
    if returns is None:
        return
    benchmark_rate = v_scalar(benchmark_rate, 0)
    bars = _bars_per_year(returns)
    if bars is None:
        return
    rate = (1 + benchmark_rate) ** (1 / bars) - 1
    downside = (rate - returns).clip(lower=0)
    return float(sqrt((downside ** 2).mean() * bars))


def jensens_alpha(returns: Series, benchmark_returns: Series) -> Float:
    """Jensen's Alpha

    The return, per bar, that the returns of a benchmark do not explain.

    Parameters:
        returns (pd.Series): Returns
        benchmark_returns (pd.Series): Returns of a benchmark
    """
    returns, benchmark = v_series(returns), v_series(benchmark_returns)
    if returns is None or benchmark is None:
        return
    pair = concat([benchmark, returns], axis=1, join="inner").dropna()
    if pair.shape[0] < 3:
        return
    return linear_regression(pair.iloc[:, 0], pair.iloc[:, 1])["a"]


def optimal_leverage(
    close: Series, benchmark_rate: IntFloat = None, period: IntFloat = None,
    log: bool = None, capital: IntFloat = None
) -> Float:
    """Optimal Leverage

    The leverage of the Kelly criterion: the excess return divided by the
    variance.

    Parameters:
        close (pd.Series): ```close``` Series
        benchmark_rate (float): Annual rate. Default: ```0```
        period (float): Bars per year. Default: ```252```
        log (bool): Use log returns. Default: ```False```
        capital (float): Multiplies the result. Default: ```1```
    """
    close = _values(close, 3)
    if close is None:
        return
    period = v_pos_default(period, RATE["TRADING_DAYS_PER_YEAR"])
    benchmark_rate = v_scalar(benchmark_rate, 0)
    capital = v_pos_default(capital, 1)

    returns = _returns(close, log)
    variance = period * returns.var()
    if not variance:
        return
    excess = period * returns.mean() - benchmark_rate
    return float(capital * excess / variance)


def pure_profit_score(close: Series) -> Float:
    """Pure Profit Score

    The annual growth rate multiplied by the correlation of the price with
    time, so that a steady growth has a better score.

    Parameters:
        close (pd.Series): ```close``` Series with a DatetimeIndex
    """
    close = _values(close, 3)
    if close is None:
        return
    time = Series(range(close.size), index=close.index, dtype=float)
    r, growth = linear_regression(time, close)["r"], cagr(close)
    if growth is None:
        return
    return float(r * growth) if r == r else 0.0


def sharpe_ratio(
    close: Series, benchmark_rate: IntFloat = None, log: bool = None,
    use_cagr: bool = None, period: IntFloat = None
) -> Float:
    """Sharpe Ratio

    The annual excess return divided by its standard deviation.

    Parameters:
        close (pd.Series): ```close``` Series
        benchmark_rate (float): Annual rate. Default: ```0```
        log (bool): Use log returns. Default: ```False```
        use_cagr (bool): Use the annual growth rate and the bars per year of
            the data. Default: ```False```
        period (float): Bars per year. Default: ```252```
    """
    close = _values(close, 3)
    if close is None:
        return
    benchmark_rate = v_scalar(benchmark_rate, 0)
    period = v_pos_default(period, RATE["TRADING_DAYS_PER_YEAR"])

    if v_bool(use_cagr, False):
        annual, deviation = cagr(close), volatility(close, log=log)
    else:
        returns = _returns(close, log)
        annual, deviation = period * returns.mean(), sqrt(period) * returns.std()
    if annual is None or not deviation:
        return
    return float((annual - benchmark_rate) / deviation)


def sortino_ratio(
    close: Series, benchmark_rate: IntFloat = None, log: bool = None
) -> Float:
    """Sortino Ratio

    The annual growth rate above a benchmark rate, divided by the downside
    deviation.

    Parameters:
        close (pd.Series): ```close``` Series with a DatetimeIndex
        benchmark_rate (float): Annual rate. Default: ```0```
        log (bool): Use log returns. Default: ```False```
    """
    close = _values(close, 3)
    if close is None:
        return
    benchmark_rate = v_scalar(benchmark_rate, 0)
    growth = cagr(close)
    deviation = downside_deviation(_returns(close, log), benchmark_rate)
    if growth is None or not deviation:
        return
    return float((growth - benchmark_rate) / deviation)


def volatility(
    close: Series, tf: str = None, returns: bool = None, log: bool = None
) -> Float:
    """Volatility

    The standard deviation of the returns. It is only available as
    ```ta.metrics.volatility```, since ```ta.volatility``` is a category.

    Parameters:
        close (pd.Series): ```close``` Series with a DatetimeIndex
        tf (str): Per ```"years"```, ```"months"```, ```"weeks"```,
            ```"days"```, ```"hours"```, ```"minutes"``` or ```"seconds"```.
            Default: ```"years"```
        returns (bool): If ```True```, ```close``` has returns instead of
            prices. Default: ```False```
        log (bool): Use log returns. Default: ```False```
    """
    close = _values(close)
    if close is None or _years(close) is None:
        return
    if not v_bool(returns, False):
        close = _returns(close, log)
        if close.size < 2:
            return
    span = total_time(close, v_str(tf, "years"))
    if span <= 0:
        return
    return float(sqrt((close.size - 1) / span) * close.std())


for _name in __all__:
    globals()[_name] = with_polars(with_inputs(globals()[_name]))
del _name
