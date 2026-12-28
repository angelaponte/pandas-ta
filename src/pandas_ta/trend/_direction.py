# -*- coding: utf-8 -*-
"""Direction and strength of a trend."""
from numba import njit
from numpy import (
    absolute, cos, errstate, full, isnan, log, nan, pi, sign, sqrt, where,
    zeros
)
from pandas import DataFrame, Series

from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import v_lowerbound, v_offset, v_pos_default
from pandas_ta.utils._arrays import (
    deviation, divide, ema, highest, lowest, shift, total, v_arrays
)
from pandas_ta.utils._pivots import on_valid
from pandas_ta.utils._result import finish

__all__ = [
    "bull_bear", "consensus", "cusum", "madrid", "trend_detect", "trend_vigor"
]


def bull_bear(
    close: Series, up: IntFloat = None, down: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Bull and Bear Market

    A bull market begins when the price has risen by ```up``` percent from its
    lowest close, a bear market when it has fallen by ```down``` percent from
    its highest close. There is no result before the first one is known.

    Sources:
        * Asger Lunde and Allan Timmermann, "Duration Dependence in Stock
          Prices", 2004

    Parameters:
        close (pd.Series): ```close``` Series
        up (float): The rise that begins a bull market, in percent.
            Default: ```20.0```
        down (float): The fall that begins a bear market, in percent, less
            than 100. Default: ```20.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: 1 in a bull and -1 in a bear market, change
            in percent since the turning point
    """
    # Validate
    up = float(v_pos_default(up, 20.0))
    down = float(v_pos_default(down, 20.0))
    if not down < 100.0:
        down = 20.0
    arrays = v_arrays(2, close)
    if arrays is None:
        return None
    offset = v_offset(offset)

    # Calculate
    # A change in percent needs a positive price
    c = where(arrays[0] > 0.0, arrays[0], nan)
    state, change = on_valid(nb_bull_bear, c, args=(up, down))

    # Offset, Fill, Name and Category
    props = f"_{up}_{down}"
    data = {f"BULL{props}": state, f"BULLr{props}": change}
    return finish(data, f"BULL{props}", "trend", close.index, offset, kwargs)


@njit(cache=True)
def nb_bull_bear(close, up, down):
    size = close.size
    states, changes = full(size, nan), full(size, nan)
    if size == 0:
        return states, changes

    rise, fall = 1.0 + up / 100.0, 1.0 - down / 100.0
    state = 0
    bottom = top = close[0]
    for t in range(size):
        price = close[t]
        # In a bull market the bottom is the turning point and stays, in a
        # bear market the top does
        if state <= 0:
            bottom = min(bottom, price)
        if state >= 0:
            top = max(top, price)

        if state <= 0 and price >= bottom * rise:
            state, top = 1, price
        elif state >= 0 and price <= top * fall:
            state, bottom = -1, price

        if state != 0:
            start = bottom if state == 1 else top
            states[t] = state
            changes[t] = 100.0 * (price / start - 1.0)
    return states, changes


def consensus(
    high: Series, low: Series, close: Series, volume: Series,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Consensus of Indicators

    How many of the usual indicators point up or down, from -100 (all down) to
    100 (all up). Twelve moving averages follow the trend, six oscillators
    look for a turn or for momentum.

    Sources:
        * Own definition

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        volume (pd.Series): ```volume``` Series
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns: mean of both, moving averages, oscillators
    """
    # Validate
    arrays = v_arrays(50, high, low, close, volume)
    if arrays is None:
        return None
    offset = v_offset(offset)

    # Calculate
    from pandas_ta.momentum import cci, macd, rsi
    from pandas_ta.overlap import ema as ta_ema, sma as ta_sma
    from pandas_ta.volume import mfi

    h, l, c, v = arrays
    sh, sl, sc, sv = (Series(x, index=close.index) for x in arrays)

    def votes():  # One after the other needs less memory
        for length in (10, 20, 30, 50, 100, 200):
            for average in (ta_sma, ta_ema):
                line = average(sc, length=length, talib=False)
                if line is not None:
                    yield _side(c - line.to_numpy(), c)

    averages = _mean_vote(votes(), c.size)

    strength = rsi(sc, length=14, talib=False)
    channel = cci(sh, sl, sc, length=20, talib=False)
    flow = mfi(sh, sl, sc, sv, length=14, talib=False)
    lines = macd(sc, fast=12, slow=26, signal=9, talib=False)
    if any(x is None for x in (strength, channel, flow, lines)):
        return None
    bottom = lowest(l, 14)
    stoch = 100.0 * divide(c - bottom, highest(h, 14) - bottom)
    oscillators = _mean_vote([
        _reversal_vote(strength.to_numpy(), 30.0, 70.0),
        _reversal_vote(stoch, 20.0, 80.0),
        _reversal_vote(channel.to_numpy(), -100.0, 100.0),
        _reversal_vote(flow.to_numpy(), 20.0, 80.0),
        _side(lines["MACDh_12_26_9"].to_numpy(), c),
        _side(c - shift(c, 10), c),
    ], c.size)

    missing = isnan(h) | isnan(l) | isnan(c) | isnan(v)
    averages[missing] = nan
    oscillators[missing] = nan

    # Offset, Fill, Name and Category
    data = {
        "CONS": (averages + oscillators) / 2.0,
        "CONSa": averages,
        "CONSo": oscillators,
    }
    return finish(data, "CONS", "trend", close.index, offset, kwargs)


def _side(difference, price):
    """1 above 0, -1 below. An average of equal prices has rounding errors."""
    same = absolute(difference) <= 1e-12 * absolute(price)
    return where(same, 0.0, sign(difference))


def _reversal_vote(x, lower, upper):
    """1 below the lower limit, -1 above the upper one, NaN if missing."""
    vote = where(x < lower, 1.0, where(x > upper, -1.0, 0.0))
    return where(isnan(x), nan, vote)


def _mean_vote(votes, size):
    """100 times the mean of the votes that are not missing on each bar."""
    result, count = zeros(size), zeros(size)
    for vote in votes:
        known = ~isnan(vote)
        result[known] += vote[known]
        count[known] += 1.0
    return 100.0 * divide(result, count)


def cusum(
    close: Series, length: Int = None, std: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """CUSUM Filter

    Adds up the returns in each direction and reports an event when a sum is
    larger than a multiple of the usual return. The trend has changed on the
    bar of an event.

    Sources:
        * E. S. Page, "Continuous Inspection Schemes", 1954
        * Marcos Lopez de Prado, "Advances in Financial Machine Learning",
          2018, section 2.5.2.1

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The number of returns for the standard deviation, at
            least 2. Default: ```50```
        std (float): The threshold in standard deviations.
            Default: ```3.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns: event (1 up, -1 down, else 0), sum of the
            rises, sum of the falls
    """
    # Validate
    length = _period(length, 50, 2)
    std = float(v_pos_default(std, 3.0))
    arrays = v_arrays(length + 2, close)
    if arrays is None:
        return None
    offset = v_offset(offset)

    # Calculate
    c = where(arrays[0] > 0.0, arrays[0], nan)
    with errstate(invalid="ignore"):
        returns = log(c / shift(c))
    limit = std * shift(deviation(returns, length, ddof=1))
    event, rises, falls = on_valid(nb_cusum, returns, limit)

    # Offset, Fill, Name and Category
    props = f"_{length}_{std}"
    data = {
        f"CUSUM{props}": event,
        f"CUSUMu{props}": rises,
        f"CUSUMd{props}": falls,
    }
    return finish(data, f"CUSUM{props}", "trend", close.index, offset, kwargs)


def _period(value, default, smallest=1):
    """An integer that is not less than the smallest one allowed."""
    value = int(v_pos_default(value, default))
    return int(v_lowerbound(value, smallest, default, strict=False))


@njit(cache=True)
def nb_cusum(returns, limit):
    size = returns.size
    event, rises, falls = zeros(size), zeros(size), zeros(size)
    up, down = 0.0, 0.0
    for t in range(size):
        up = max(0.0, up + returns[t])
        down = min(0.0, down + returns[t])
        if up > limit[t]:
            event[t], up = 1.0, 0.0
        elif down < -limit[t]:
            event[t], down = -1.0, 0.0
        rises[t], falls[t] = up, down
    return event, rises, falls


def madrid(
    close: Series, length: Int = None, medium: Int = None, fast: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Madrid Trend Squeeze

    The distance of the close and of two moving averages from a slow one. All
    three above 0 show a trend up, all below 0 a trend down, and lines close
    to each other a squeeze.

    Sources:
        * Madrid

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period of the slow average. Default: ```34```
        medium (int): The period of the medium average. Default: ```13```
        fast (int): The period of the fast average. Default: ```5```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns: distance of the close, of the medium
            average, of the fast average
    """
    # Validate
    length = _period(length, 34)
    medium = _period(medium, 13)
    fast = _period(fast, 5)
    arrays = v_arrays(length, close)
    if arrays is None:
        return None
    offset = v_offset(offset)

    # Calculate
    c = arrays[0]
    slow = ema(c, length)

    # Offset, Fill, Name and Category
    props = f"_{length}_{medium}_{fast}"
    data = {
        f"MADRID{props}": c - slow,
        f"MADRIDm{props}": ema(c, medium) - slow,
        f"MADRIDf{props}": ema(c, fast) - slow,
    }
    return finish(
        data, f"MADRID{props}", "trend", close.index, offset, kwargs
    )


def trend_detect(
    close: Series, length: Int = None, multiplier: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Trend Detection Index

    Compares the sum of the momentum with its size over a longer time. A
    positive index shows a trend, in the direction of the second column, and a
    negative one a market without a trend.

    Sources:
        * M. H. Pee, "Trend Detection Index", Stocks & Commodities,
          October 2001

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        multiplier (int): The longer time, in periods. Default: ```2```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: index, direction
    """
    # Validate
    length = _period(length, 20)
    multiplier = _period(multiplier, 2)
    arrays = v_arrays((multiplier + 1) * length, close)
    if arrays is None:
        return None
    offset = v_offset(offset)

    # Calculate
    c = arrays[0]
    momentum = c - shift(c, length)
    size = absolute(momentum)
    direction = total(momentum, length)
    index = absolute(direction) - (
        total(size, multiplier * length) - total(size, length)
    )

    # Offset, Fill, Name and Category
    props = f"_{length}_{multiplier}"
    data = {f"TDETECT{props}": index, f"TDETECTd{props}": direction}
    return finish(
        data, f"TDETECT{props}", "trend", close.index, offset, kwargs
    )


def trend_vigor(
    close: Series, length: Int = None, delta: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Trend Vigor

    The change of the price over one cycle, compared with the size of the
    cycle. Beyond 1 and -1 there is a trend, between them the cycle is larger.
    The signal and its lead show the phase of the cycle.

    Sources:
        * John Ehlers and Ric Way

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period of the cycle, at least 5. Default: ```20```
        delta (float): The half width of the filter, as a part of the
            period, between 0 and ```length / 8```. Default: ```0.1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns: trend vigor, signal, lead of the signal
    """
    # Validate
    length = _period(length, 20, 5)
    delta = float(v_pos_default(delta, 0.1))
    if not delta < length / 8.0:
        delta = 0.1
    arrays = v_arrays(2 * length, close)
    if arrays is None:
        return None
    offset = v_offset(offset)

    # Calculate
    vigor, signal, lead = on_valid(
        nb_trend_vigor, *arrays, args=(length, delta)
    )

    # Offset, Fill, Name and Category
    data = {
        f"TVIGOR_{length}": vigor,
        f"TVIGORs_{length}": signal,
        f"TVIGORl_{length}": lead,
    }
    return finish(
        data, f"TVIGOR_{length}", "trend", close.index, offset, kwargs
    )


@njit(cache=True)
def nb_trend_vigor(close, length, delta):
    size = close.size
    vigor, signal = full(size, nan), full(size, nan)
    lead = full(size, nan)

    b = cos(2.0 * pi / length)
    g = 1.0 / cos(4.0 * pi * delta / length)
    a = g - sqrt(g * g - 1.0)
    wave, quarter = zeros(size), zeros(size)
    for t in range(2, size):
        wave[t] = (
            (1.0 - a) / 2.0 * (close[t] - close[t - 2])
            + b * (1.0 + a) * wave[t - 1] - a * wave[t - 2]
        )
        quarter[t] = length / (2.0 * pi) * (wave[t] - wave[t - 1])

    for t in range(length, size):
        # Summed again on each bar: a running sum would keep rounding errors
        power = 0.0
        for i in range(t - length + 1, t + 1):
            power += wave[i] * wave[i] + quarter[i] * quarter[i]
        amplitude = sqrt(power / length)
        if amplitude > 0.0:
            ratio = (close[t] - close[t - length]) / (2.0 * amplitude)
            vigor[t] = max(-2.0, min(2.0, ratio))
            signal[t] = wave[t] / amplitude
            lead[t] = (wave[t] + quarter[t]) / (sqrt(2.0) * amplitude)
    return vigor, signal, lead
