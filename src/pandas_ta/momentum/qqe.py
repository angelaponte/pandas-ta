# -*- coding: utf-8 -*-
from numba import njit
from numpy import (
    full, int64, isnan, maximum, minimum, nan, ones, zeros
)
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.ma import ma
from pandas_ta.utils import (
    v_bool,
    v_drift,
    v_mamode,
    v_offset,
    v_pos_default,
    v_scalar,
    v_series
)
from .rsi import rsi


@njit(cache=True)
def nb_qqe(rsi_ma, lower, upper):
    m = rsi_ma.size
    long, short, trend = zeros(m), zeros(m), ones(m, dtype=int64)
    qqe, qqe_long, qqe_short = full(m, rsi_ma[0]), full(m, nan), full(m, nan)
    for i in range(1, m):
        c_rsi, p_rsi = rsi_ma[i], rsi_ma[i - 1]
        c_long, c_short = long[i - 1], short[i - 1]
        p_long = long[i - 2] if i > 1 else 0.0
        p_short = short[i - 2] if i > 1 else 0.0

        # Long Line
        if p_rsi > c_long and c_rsi > c_long:
            long[i] = maximum(c_long, lower[i])
        else:
            long[i] = lower[i]

        # Short Line
        if p_rsi < c_short and c_rsi < c_short:
            short[i] = minimum(c_short, upper[i])
        else:
            short[i] = upper[i]

        # Trend & QQE Calculation
        # Long: Current RSI_MA value Crosses the Prior Short Line Value
        # Short: Current RSI_MA Crosses the Prior Long Line Value
        if (c_rsi > c_short and p_rsi < p_short) or \
            (c_rsi <= c_short and p_rsi >= p_short):
            trend[i] = 1
        elif (c_rsi > c_long and p_rsi < p_long) or \
            (c_rsi <= c_long and p_rsi >= p_long):
            trend[i] = -1
        else:
            trend[i] = trend[i - 1]

        if trend[i] == 1:
            qqe[i] = qqe_long[i] = long[i]
        else:
            qqe[i] = qqe_short[i] = short[i]
    return qqe, qqe_long, qqe_short, long, short, trend


def qqe(
    close: Series,
    length: Int = None, smooth: Int = None, factor: IntFloat = None,
    mamode: str = None, drift: Int = None, offset: Int = None,
    bands: bool = None, **kwargs: DictLike
) -> DataFrame:
    """Quantitative Qualitative Estimation

    This indicator is similar to SuperTrend but uses a Smoothed ```rsi```
    with upper and lower bands.

    Sources:
        * [prorealcode](https://www.prorealcode.com/prorealtime-indicators/qqe-quantitative-qualitative-estimation/)
        * [tradingpedia](https://www.tradingpedia.com/forex-trading-indicators/quantitative-qualitative-estimation)
        * [tradingview](https://www.tradingview.com/script/IYfA9R2k-QQE-MT4/)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): RSI period. Default: ```14```
        smooth (int): RSI smoothing period. Default: ```5```
        factor (float): QQE Factor. Default: ```4.236```
        mamode (str): See ```help(ta.ma)```. Default: ```"ema"```
        bands (bool): Include both bands and the trend.
            Default: ```False```
        drift (int): Difference amount. Default: ```1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 4 columns, or 7 with the bands

    Tip: Trend
        * Long: When the Smoothed RSI crosses the previous upperband.
        * Short: When the Smoothed RSI crosses the previous lowerband.

    Note: See also
        * QQE.mq5 by EarnForex Copyright © 2010
        * Tim Hyder (2008) version
        * Roman Ignatov (2006) version
    """
    # Validate
    length = v_pos_default(length, 14)
    smooth = v_pos_default(smooth, 5)
    wilders_length = 2 * length - 1
    _length = wilders_length + smooth
    close = v_series(close, _length)

    if close is None:
        return

    factor = v_scalar(factor, 4.236)
    mamode = v_mamode(mamode, "ema")
    bands = v_bool(bands, False)
    drift = v_drift(drift)
    offset = v_offset(offset)

    # Calculate
    rsi_ = rsi(close, length)
    _mode = mamode.lower()[0] if mamode != "ema" else ""
    rsi_ma = ma(mamode, rsi_, length=smooth)
    if rsi_ma is None:
        return  # Not enough data

    # RSI MA True Range
    rsi_ma_tr = rsi_ma.diff(drift).abs()
    if all(isnan(rsi_ma_tr)):
        return

    # Double Smooth the RSI MA True Range using Wilder's Length with a default
    # width of 4.236.
    smoothed_rsi_tr_ma = ma("ema", rsi_ma_tr, length=wilders_length)
    if all(isnan(smoothed_rsi_tr_ma)):
        return  # Emergency Break
    dar = factor * ma("ema", smoothed_rsi_tr_ma, length=wilders_length)
    if all(isnan(dar)):
        return  # Emergency Break

    # Create the Upper and Lower Bands around RSI MA.
    upperband = rsi_ma + dar
    lowerband = rsi_ma - dar

    qqe, qqe_long, qqe_short, long, short, trend = nb_qqe(
        rsi_ma.to_numpy(), lowerband.to_numpy(), upperband.to_numpy()
    )
    qqe = Series(qqe, index=close.index)
    qqe_long = Series(qqe_long, index=close.index)
    qqe_short = Series(qqe_short, index=close.index)
    long = Series(long, index=close.index)
    short = Series(short, index=close.index)
    trend = Series(trend, index=close.index)

    # Offset
    if offset != 0:
        rsi_ma = rsi_ma.shift(offset)
        qqe = qqe.shift(offset)
        qqe_long = qqe_long.shift(offset)
        qqe_short = qqe_short.shift(offset)
        long = long.shift(offset)
        short = short.shift(offset)
        trend = trend.shift(offset)

    # Fill
    if "fillna" in kwargs:
        rsi_ma.fillna(kwargs["fillna"], inplace=True)
        qqe.fillna(kwargs["fillna"], inplace=True)
        qqe_long.fillna(kwargs["fillna"], inplace=True)
        qqe_short.fillna(kwargs["fillna"], inplace=True)
        long.fillna(kwargs["fillna"], inplace=True)
        short.fillna(kwargs["fillna"], inplace=True)
        trend.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    _props = f"{_mode}_{length}_{smooth}_{factor}"
    qqe.name = f"QQE{_props}"
    rsi_ma.name = f"QQE{_props}_RSI{_mode.upper()}MA"
    qqe_long.name = f"QQEl{_props}"
    qqe_short.name = f"QQEs{_props}"
    qqe.category = rsi_ma.category = "momentum"
    qqe_long.category = qqe_short.category = qqe.category

    data = {
        qqe.name: qqe,
        rsi_ma.name: rsi_ma,
        qqe_long.name: qqe_long,
        qqe_short.name: qqe_short
    }
    if bands:
        data[f"QQEb_l{_props}"] = long
        data[f"QQEb_s{_props}"] = short
        data[f"QQEd{_props}"] = trend
    df = DataFrame(data, index=close.index)
    df.name = f"QQE{_props}"
    df.category = qqe.category

    return df
